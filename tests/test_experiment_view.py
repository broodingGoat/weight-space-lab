import copy
import json
import tempfile
import unittest
from pathlib import Path

from tool.core import atomic_json, digest
from tool.evaluate import test_identity
from tool.experiment_view import task_comparison
from tool.candidate_trace import trace_request


class SavedExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.directory = self.root / ('a' * 32)
        self.directory.mkdir()
        base = self.root / 'base'
        base.mkdir()
        atomic_json(base / 'config.json', {'num_hidden_layers': 2})
        self.oracle = {'id': 'coding-01', 'split': 'development', 'function': 'f',
                       'tests': [{'args': [1], 'expected': 2}]}
        manifest = self.root / 'oracles.json'
        atomic_json(manifest, {'tasks': [self.oracle]})
        self.request = {'config': {'models': {'base': {'path': str(base)}}}, 'experiment_plan': {
            'manifest_path': str(manifest), 'development_manifest_sha256': digest(manifest.read_bytes()),
            'tasks': [{'id': 'coding-01', 'task': {'title': 'f', 'implementation_task': 'Return x+1 in a Python fence', 'constraints': []}}]}}
        self.report = {'status': 'complete', 'tuning_ids': ['coding-01'], 'check_ids': [], 'ledger': []}
        for index, variant in enumerate(('base', 'final', 'half'), 1):
            artifact = self.root / ('artifact-' + variant)
            artifact.mkdir()
            (artifact / 'adapter_model.safetensors').write_bytes(variant.encode())
            atomic_json(artifact / 'adapter_config.json', {'r': 2})
            hashes = {n: digest((artifact / n).read_bytes()) for n in ('adapter_model.safetensors', 'adapter_config.json')}
            run_id = str(index) * 32
            response = {'raw_response': 'def f(x): return x+1', 'input_token_ids': [1, 2, 3], 'generated_token_ids': [4],
                        'generation_profile_verified': True, 'adapter_source': {'files': hashes},
                        'source': {'content_sha256': 'base-hash'}, 'rendered_prompt_sha256': 'prompt',
                        'generation_config': {}, 'versions': {}, 'python': '3', 'gpu': 'tiny', 'tokenizer_sha256': 'tokenizer'}
            atomic_json(self.root / run_id / ('base.json' if variant == 'base' else 'adapter.json'), response)
            score = {'strict_pass': False, 'lenient_pass': True, 'response_sha256': digest(response['raw_response'].encode()),
                     'test_sha256': test_identity(self.oracle), 'scorer_sha256': 'saved-scorer', 'extraction': {'version': 'saved'},
                     'extracted': {'strict': False, 'lenient': True, 'origin': 'whole_bare_source', 'code': response['raw_response']},
                     'cases': [{'index': 0, 'verdict': 'passed', 'actual': {'status': 'returned', 'value': ['int', 2]}}]}
            cell = {'task_id': 'coding-01', 'run_id': run_id, 'role': 'base' if variant == 'base' else 'adapter',
                    'score': {k: score[k] for k in ('strict_pass', 'lenient_pass', 'test_sha256')}}
            atomic_json(self.directory / (variant + '-scores.json'), {'cells': [{'task_id': 'coding-01', 'run_id': run_id, 'score': score}]})
            self.report['ledger'].append({'candidate_id': variant, 'category': 'programmed_edit' if variant == 'half' else 'base_anchor' if variant == 'base' else 'checkpoint_rollback',
                'spec': {'parent': 'final'} if variant == 'half' else None, 'adapter_path': str(artifact),
                'weight_sha256': hashes['adapter_model.safetensors'], 'cells': [cell]})

    def test_saved_score_explains_format_and_contains_expected_and_actual(self):
        result = task_comparison(self.directory, self.request, self.report, 'half', 'coding-01')
        self.assertEqual([v['candidate_id'] for v in result['variants']], ['base', 'final', 'half'])
        selected = result['variants'][-1]
        self.assertTrue(selected['functional_pass'])
        self.assertFalse(selected['format_pass'])
        self.assertIn('bare Python', selected['format_reason'])
        self.assertEqual(selected['cases'][0]['expected'], {'value': 2})
        self.assertEqual(selected['cases'][0]['actual']['value'], ['int', 2])

    def test_tampered_response_and_changed_manifest_refused(self):
        path = self.root / ('3' * 32) / 'adapter.json'
        result = json.loads(path.read_text())
        result['raw_response'] += '\n# changed'
        atomic_json(path, result)
        with self.assertRaisesRegex(ValueError, 'identity'):
            task_comparison(self.directory, self.request, self.report, 'half', 'coding-01')
        Path(self.request['experiment_plan']['manifest_path']).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'manifest changed'):
            task_comparison(self.directory, self.request, self.report, 'half', 'coding-01')

    def test_partially_completed_experiment_keeps_available_evidence_readable(self):
        report = copy.deepcopy(self.report)
        report['ledger'] = report['ledger'][:1]
        result = task_comparison(self.directory, self.request, report, 'base', 'coding-01')
        self.assertEqual([v['candidate_id'] for v in result['variants']], ['base'])

    def test_development_membership_required(self):
        for task_id in ('holdout-01', 'coding-99'):
            with self.subTest(task_id=task_id), self.assertRaises(ValueError):
                task_comparison(self.directory, self.request, self.report, 'half', task_id)
            with self.assertRaises(ValueError):
                trace_request(self.directory, self.request, self.report, 'half', task_id, {})

    def test_candidate_trace_uses_real_parent_and_frozen_prompt(self):
        request = trace_request(self.directory, self.request, self.report, 'half', 'coding-01', {'capture_layers': 'all', 'last_tokens': 2})
        self.assertEqual(request['kind'], 'candidate-trace')
        self.assertEqual(request['trace_plan']['sources']['parent']['candidate_id'], 'final')
        self.assertEqual(request['trace_plan']['input_token_ids'], [1, 2, 3])
        self.assertEqual(request['trace_plan']['positions'], [1, 2])
        self.assertEqual(request['trace_plan']['capture_layers'], [0, 1])
        self.assertEqual(request['trace_plan']['continuation_tokens'], 0)
        for spec in ({'last_tokens': 33}, {'capture_layers': [2]}, {'capture_layers': [True]}, {'capture_layers': []}, {'unexpected': 1}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                trace_request(self.directory, self.request, self.report, 'half', 'coding-01', spec)
        with self.assertRaises(ValueError):
            trace_request(self.directory, self.request, self.report, 'final', 'coding-01', {})

    def test_candidate_trace_rejects_changed_artifacts_or_unmatched_inputs(self):
        path = self.root / ('3' * 32) / 'adapter.json'
        original = json.loads(path.read_text())
        changed = copy.deepcopy(original)
        changed['input_token_ids'] = [9]
        atomic_json(path, changed)
        with self.assertRaisesRegex(ValueError, 'matched inputs'):
            trace_request(self.directory, self.request, self.report, 'half', 'coding-01', {})
        atomic_json(path, original)
        artifact = Path(self.report['ledger'][-1]['adapter_path'])
        (artifact / 'adapter_model.safetensors').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'adapter changed'):
            trace_request(self.directory, self.request, self.report, 'half', 'coding-01', {})
