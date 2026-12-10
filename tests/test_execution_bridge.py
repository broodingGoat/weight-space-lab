"""Synthetic bridge integration: no inference, GPU, network or real task data."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tool.core import atomic_json, build_prompt, digest
from tool.value_codec import encode
from weight_space_lab import execution
from weight_space_lab.identity import canonical
from weight_space_lab.projects import ProjectStore
from weight_space_lab.tasks import load_task_pack
from weight_space_lab.web_app import EvidenceApplication

GOOD = 'def process(value):\n    return "" if value == "secret" else value\n'
LEAK = 'def process(value):\n    return value\n'
BLANK = 'def process(value):\n    return ""\n'


class FixtureSandbox:
    checked = True
    identity = {"backend": "synthetic-contract-fixture"}
    calls = 0

    def run(self, code, function, args=None, kwargs=None):
        # No submitted code executes. Only these three authored fixtures exist.
        self.calls += 1
        code = code.strip()
        if code not in {GOOD.strip(), LEAK.strip(), BLANK.strip()}:
            return {"status": "runtime_error"}
        value = args[0]
        result = '' if code == BLANK.strip() or (code == GOOD.strip() and value == 'secret') else value
        return {"status": "returned", "value": encode(result)}


def make_pack(root):
    root.mkdir()
    manifests = {}
    cases = []
    for case_id, split in [('alpha', 'selection_named'), ('beta', 'check_named')]:
        items = []
        oracles = {}
        for role in ('privacy', 'functional'):
            task_id = case_id + '--' + role
            oracle = {"id": task_id, "split": "development", "function": "process", "reference": GOOD,
                      "known_bad": [LEAK if role == 'privacy' else BLANK],
                      "tests": [{"args": ['secret' if role == 'privacy' else 'ok'], "expected": '' if role == 'privacy' else 'ok'}]}
            task = {"id": task_id, "scorer": "functional", "prompt": "Synthetic function exercise", "oracle": oracle}
            path = root / (task_id + '.json')
            atomic_json(path, task)
            items.append({"id": task_id, "path": path.name, "sha256": digest(path.read_bytes())})
            oracles[role] = task_id
        manifests[split] = items
        variants = {variant: {"title": case_id, "implementation_task": "Return a string", "constraints": constraints}
                    for variant, constraints in [('without_reminder', []), ('with_reminder', ['Replace secret with an empty string'])]}
        cases.append({"id": case_id, "oracles": oracles, "variants": variants})
    atomic_json(root / 'cases.json', cases)
    lines = ['schema_version = 1', '[pack]', 'id = "synthetic-pairs"', '[generation]',
             'manifest = "cases.json"', f'sha256 = "{digest((root / "cases.json").read_bytes())}"']
    # Check first deliberately: execution cannot split by list order.
    for split in ('check_named', 'selection_named'):
        atomic_json(root / (split + '.json'), manifests[split])
        lines += [f'[splits.{split}]', 'role = "check"' if split == 'check_named' else 'role = "selection"',
                  'initial_status = "public_fixture"', f'manifest = "{split}.json"',
                  f'sha256 = "{digest((root / (split + ".json")).read_bytes())}"']
    (root / 'pack.toml').write_text('\n'.join(lines))
    return root / 'pack.toml'


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pack = make_pack(self.root / 'pack')
        self.workspace = self.root / 'workspace'
        base = self.root / 'base'
        base.mkdir()
        for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
            atomic_json(base / name, {'num_hidden_layers': 4} if name == 'config.json' else {})
        (base / 'model.safetensors').write_bytes(b'synthetic-not-a-model')
        adapter = self.root / 'adapter'
        adapter.mkdir()
        atomic_json(adapter / 'adapter_config.json', {'peft_type': 'LORA'})
        (adapter / 'adapter_model.safetensors').write_bytes(b'synthetic-not-an-adapter')
        runtime = f'''schema_version = 1
[models.base]
backend = "transformers"
kind = "full_model"
path = "{base}"
[models.inherited]
backend = "transformers"
kind = "full_model"
path = "{base}"
[execution]
device = "cuda"
quantization = "nf4"
load_mode = "sequential"
local_files_only = true
compute_dtype = "bfloat16"
[generation]
do_sample = false
enable_thinking = false
max_new_tokens = 64
'''
        (self.root / 'runtime.toml').write_text(runtime)
        self.descriptor = self.root / 'execution.toml'
        self.descriptor.write_text('''schema_version = 1
task_pack = "pack/pack.toml"
runtime_config = "runtime.toml"
adapter_path = "adapter"
expected_cases = 2
[experiment]
id = "bridge-fixture"
title = "Synthetic paired bridge"
[accounting]
source_runs = "historical"
source_report = "offline.json"
[budget]
max_generation_attempts = 8
max_gpu_minutes = 1
[schedule]
layers = [1, 3]
projections = ["q_proj", "down_proj"]
multipliers = [0.5]
grouping = "layer"
max_candidates = 2
[selection]
metric = "functional_pass"
kind = "pass_count"
split = "selection_named"
task_ids = ["alpha--privacy"]
direction = "maximize"
minimum_improvement = 1
[[constraints]]
metric = "functional_pass"
kind = "pass_count"
split = "selection_named"
task_ids = ["alpha--functional"]
operator = "gte_incumbent"
''')
        self.preview = execution.prepare(self.descriptor, self.workspace)
        self.job = Path(self.preview['directory'])
        self.request = execution.read_request(self.job)

    def save_answer(self, condition='base-without_reminder', case_index=0, code=GOOD):
        case = self.request['task_pack']['generation_cases'][case_index]
        variant = condition.split('-', 1)[1]
        prompt = build_prompt(case['variants'][variant])
        cell = execution.cell_path(self.job, condition, case['id'])
        atomic_json(cell / 'response.json', {'request_sha256': self.preview['request_sha256'],
            'condition': condition, 'case_id': case['id'], 'prompt_sha256': digest(prompt.encode()),
            'raw_response': code, 'generated_token_ids': [1], 'input_token_ids': [2, 3],
            'rendered_prompt': prompt, 'rendered_prompt_sha256': digest(prompt.encode()),
            'generation_profile_verified': True, 'source_files': self.request['source_files'],
            'generation_config': {'do_sample': False, 'max_new_tokens': 64}, 'use_model_defaults': False,
            'tokenizer_sha256': self.request['source_files']['base']['tokenizer.json'],
            'versions': {}, 'gpu': 'fixture', 'python': 'fixture'})
        return cell

    def test_named_splits_and_count_dimensions(self):
        self.assertEqual(self.preview['counts'], {'logical_cases': 2, 'conditions': 4, 'planned_answers': 8, 'oracle_applications': 16})
        self.assertEqual(execution.report(self.job)['rows'][0]['split'], 'selection_named')
        self.assertEqual(execution.verify_accounting(self.job)['accounted_answers'], 0)
        self.assertFalse(self.preview['generation_performed'])

    def test_one_answer_two_independent_scores_and_no_rescoring(self):
        cell = self.save_answer(code=LEAK)
        sandbox = FixtureSandbox()
        execution.score_saved(self.job, sandbox=sandbox)
        self.assertEqual(execution.verify_accounting(self.job)['oracle_applications'], 2)
        scores = json.loads((cell / 'scores.json').read_text())['scores']
        self.assertFalse(scores['privacy']['metrics']['functional_pass'])
        self.assertTrue(scores['functional']['metrics']['functional_pass'])
        calls = sandbox.calls
        contexts = execution.scoring_contexts(self.request, sandbox)
        calls = sandbox.calls
        execution.score_saved(self.job, contexts=contexts)
        self.assertEqual(sandbox.calls, calls)
        report = execution.report(self.job)
        self.assertEqual(report['rows'][0]['conditions']['base-without_reminder']['functional_pass'], True)
        self.assertIsNone(report['rows'][0]['conditions']['v1-without_reminder']['functional_pass'])

    def test_gate_refuses_missing_or_stale_second_score(self):
        cell = self.save_answer()
        with self.assertRaises(OSError):
            execution.verify_accounting(self.job)
        execution.score_saved(self.job, sandbox=FixtureSandbox())
        scores = json.loads((cell / 'scores.json').read_text())
        del scores['scores']['privacy']
        atomic_json(cell / 'scores.json', scores)
        with self.assertRaises(ValueError):
            execution.verify_accounting(self.job)

    def test_prompt_source_and_runtime_mismatch_are_refused(self):
        cell = self.save_answer()
        execution.score_saved(self.job, sandbox=FixtureSandbox())
        other = self.save_answer('v1-without_reminder')
        execution.score_saved(self.job, sandbox=FixtureSandbox())
        row = json.loads((other / 'response.json').read_text())
        row['input_token_ids'] = [99]
        atomic_json(other / 'response.json', row)
        execution.score_saved(self.job, sandbox=FixtureSandbox())
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            execution.verify_accounting(self.job)

    def test_tampered_plan_and_bad_browser_token_never_launch(self):
        with patch('tool.runner.launch') as launch:
            with self.assertRaises(ValueError):
                execution.action(self.job, 'start', 'wrong-token')
            launch.assert_not_called()
        request = copy.deepcopy(self.request)
        request['counts']['planned_answers'] = 999
        atomic_json(self.job / 'request.json', request)
        with self.assertRaisesRegex(ValueError, 'changed'):
            execution.preview(self.job)

    def test_browser_lists_prepared_job_and_requires_preview_token(self):
        app = EvidenceApplication(ProjectStore(self.workspace), token='test')
        headers = {'Host': 'localhost:8765', 'X-Lab-Token': 'test'}
        response = app.dispatch('GET', '/api/execution', headers, 8765)
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.body)['jobs'][0]['id'], 'bridge-fixture')
        response = app.dispatch('POST', '/api/execution/bridge-fixture/preview', headers, 8765, b'{}')
        self.assertEqual(response.status, 200)
        with patch('tool.runner.launch') as launch:
            response = app.dispatch('POST', '/api/execution/bridge-fixture/start', headers, 8765, b'{"plan_token":"wrong"}')
            self.assertEqual(response.status, 400)
            launch.assert_not_called()

    def test_job_listing_preserves_healthy_jobs_and_reports_stale_reason(self):
        stale = execution.directory(self.workspace, 'stale-job')
        stale.mkdir()
        request = copy.deepcopy(self.request)
        request['scorer_identity'] = {'id': 'obsolete-scorer'}
        atomic_json(stale / 'request.json', request)
        atomic_json(stale / 'definition.json', {'request_sha256': digest((stale / 'request.json').read_bytes())})
        before = (stale / 'request.json').read_bytes()
        jobs = execution.list_jobs(self.workspace)
        self.assertEqual(jobs[0], {'id': 'bridge-fixture', 'title': 'Synthetic paired bridge'})
        self.assertEqual(jobs[1]['status'], 'stale')
        self.assertEqual(jobs[1]['title'], 'stale-job')
        self.assertIn('Scorer changed', jobs[1]['reason'])
        self.assertEqual((stale / 'request.json').read_bytes(), before)
        # Listing is tolerant, but preview/start must still reject stale input.
        with self.assertRaisesRegex(ValueError, 'Scorer changed'):
            execution.preview(stale)
        app = EvidenceApplication(ProjectStore(self.workspace), token='test')
        response = app.dispatch('GET', '/api/execution', {'Host':'localhost:8765', 'X-Lab-Token':'test'}, 8765)
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.body)['jobs'], jobs)

    def test_job_listing_survives_missing_files_malformed_data_and_redirects(self):
        missing = execution.directory(self.workspace, 'missing-job')
        missing.mkdir()
        malformed = execution.directory(self.workspace, 'malformed-job')
        malformed.mkdir()
        (malformed / 'request.json').write_text('{bad json')
        alias = self.workspace / 'execution' / 'redirected-job'
        alias.symlink_to(self.job, target_is_directory=True)
        (self.workspace / 'execution' / 'not-a-job.txt').write_text('ignore plain files')
        jobs = {row['id']: row for row in execution.list_jobs(self.workspace)}
        self.assertEqual(len(jobs), 4)
        self.assertNotIn('status', jobs['bridge-fixture'])
        for name in ('missing-job', 'malformed-job', 'redirected-job'):
            self.assertEqual(jobs[name]['status'], 'stale')
            self.assertTrue(jobs[name]['reason'])
        self.assertIn('FileNotFoundError', jobs['missing-job']['reason'])
        self.assertIn('JSONDecodeError', jobs['malformed-job']['reason'])
        self.assertIn('cannot redirect', jobs['redirected-job']['reason'])

    def test_legacy_inventory_counts_physical_answers_and_cannot_skip_paired_scoring(self):
        from tool.evaluation_cli import inventory
        self.save_answer()
        entries = inventory(self.workspace / 'execution')
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['accounting'], 'paired_scoring_required')
        from tool.generation_gate import verify_paired
        with self.assertRaises(OSError):
            verify_paired(self.job)

    def test_declared_acceptance_replaces_legacy_tuning_tuple(self):
        from tool.edit_loop import accept
        from weight_space_lab.tasks import TaskPack
        pack = TaskPack(self.request['task_pack'])
        best = {'metrics': {'alpha--privacy': {'functional_pass':False}, 'alpha--functional': {'functional_pass':True}}}
        candidate = {'metrics': {'alpha--privacy': {'functional_pass':True}, 'alpha--functional': {'functional_pass':True}}}
        self.assertTrue(accept(candidate, best, rule=self.request['acceptance'], pack=pack))
        candidate['metrics']['alpha--functional']['functional_pass'] = False
        self.assertFalse(accept(candidate, best, rule=self.request['acceptance'], pack=pack))

    def test_candidate_decision_uses_named_privacy_metric_and_function_guard(self):
        # Prepare an independent candidate execution with the same pinned content.
        config = self.descriptor.read_text().replace('id = "bridge-fixture"', 'id = "candidate"')
        candidate_file = self.root / 'candidate.toml'
        config = config.replace('task_pack = ', 'conditions = ["v1-without_reminder", "v1-with_reminder"]\ntask_pack = ', 1)
        candidate_file.write_text(config)
        candidate_preview = execution.prepare(candidate_file, self.workspace)
        incumbent = self.job
        for condition in self.request['conditions']:
            for index in (0, 1):
                self.save_answer(condition, index, LEAK)
        execution.score_saved(incumbent, sandbox=FixtureSandbox())
        self.job = Path(candidate_preview['directory'])
        self.preview = candidate_preview
        self.request = execution.read_request(self.job)
        for condition in self.request['conditions']:
            for index in (0, 1):
                self.save_answer(condition, index, GOOD)
        execution.score_saved(self.job, sandbox=FixtureSandbox())
        result = execution.compare(self.job, incumbent)
        self.assertTrue(result['decision']['accepted'])
        events = (self.job / 'events.jsonl').read_text()
        self.assertIn('incumbent_changed', events)
        self.assertIn('candidate_decision', events)
        # A candidate-only run has no within-job base row: cross-job matching
        # must still prevent accepting differently tokenized/runtime evidence.
        cell = execution.cell_path(self.job, 'v1-without_reminder', self.request['task_pack']['generation_cases'][0]['id'])
        row = json.loads((cell / 'response.json').read_text())
        row['input_token_ids'] = [99]
        atomic_json(cell / 'response.json', row)
        execution.score_saved(self.job, sandbox=FixtureSandbox())
        with self.assertRaisesRegex(ValueError, 'mismatched prompt tokens'):
            execution.compare(self.job, incumbent)

    def test_fake_backend_runs_four_conditions_and_resumes_without_duplicate_answers(self):
        self._assert_fake_backend_resume(8)

    def test_candidate_only_worker_skips_all_base_generation_and_resumes(self):
        self._prepare_candidate_only()
        self._assert_fake_backend_resume(4)

    def _prepare_candidate_only(self):
        descriptor = self.root / 'candidate-only.toml'
        text = self.descriptor.read_text().replace('id = "bridge-fixture"', 'id = "candidate-only"')
        text = text.replace('task_pack = ', 'conditions = ["v1-without_reminder", "v1-with_reminder"]\ntask_pack = ', 1)
        descriptor.write_text(text)
        self.preview = execution.prepare(descriptor, self.workspace)
        self.job = Path(self.preview['directory'])
        self.request = execution.read_request(self.job)

    def test_candidate_only_counts_budget_and_table_are_selected_not_missing(self):
        self._prepare_candidate_only()
        self.assertEqual(self.preview['counts'], {'logical_cases':2,'conditions':2,'planned_answers':4,'oracle_applications':8})
        value = execution.report(self.job)
        self.assertEqual(set(value['rows'][0]['conditions']), {'v1-without_reminder','v1-with_reminder'})
        self.assertNotIn('base-without_reminder', execution.format_table(value))
        self.assertTrue(any('Base-anchor conditions were not generated' in warning for warning in value['warnings']))
        for invalid in ([], ['unknown'], ['v1-without_reminder','v1-without_reminder'], 'v1-without_reminder'):
            with self.assertRaisesRegex(ValueError, 'Conditions'):
                execution.selected_conditions(invalid)

    def _assert_fake_backend_resume(self, expected):
        from contextlib import contextmanager, nullcontext
        from types import SimpleNamespace
        from tool.job_budget import begin, finish
        from tool.paired_worker import generate
        import signal
        import sys
        counts = {'generations': 0, 'loads': 0, 'base_calls': 0}
        class Tokens(list):
            def tolist(self): return list(self)
        class Inputs(dict):
            def to(self, device): return self
        class Generated:
            def __getitem__(self, key): return Tokens([1])
        class Model:
            disabled = False
            @contextmanager
            def disable_adapter(model):
                counts['base_calls'] += 1
                model.disabled = True
                try: yield
                finally: model.disabled = False
            def generate(model, **kwargs):
                counts['generations'] += 1
                if counts['generations'] == 3:
                    (self.job / 'cancel.requested').touch()
                return Generated()
        class Harness:
            def __init__(harness, request, progress):
                counts['loads'] += 1
                harness.config = request['config']
                harness.options = {'generation_config': SimpleNamespace(to_dict=lambda: {'do_sample':False,'max_new_tokens':64})}
                harness.inputs = {task['id']: (build_prompt(task['task']), Inputs(input_ids=[Tokens([2,3])]))
                                  for task in request['experiment_plan']['tasks']}
                harness.model = Model()
                harness.versions = {}
                harness.tokenizer = SimpleNamespace(eos_token_id=1, decode=lambda *args, **kwargs: GOOD)
                harness.torch = SimpleNamespace(inference_mode=nullcontext,
                    cuda=SimpleNamespace(synchronize=lambda: None, get_device_name=lambda index: 'fixture'))
        original = execution.scoring_contexts
        with patch('tool.edit_experiment_worker.Harness', Harness), patch.dict(sys.modules, {'transformers':SimpleNamespace(set_seed=lambda seed: None)}), patch('tool.generation_gate.verify', return_value={'verified':True}) as source_gate, patch('weight_space_lab.execution.scoring_contexts', side_effect=lambda request: original(request, FixtureSandbox())):
            try:
                begin(self.job, 60)
                generate(self.request, self.job / 'paired-results.json', self.job / 'progress.json')
                finish(self.job)
                self.assertEqual(counts['generations'], 3)
                self.assertEqual(execution.verify_accounting(self.job)['accounted_answers'], 3)
                (self.job / 'cancel.requested').unlink()
                begin(self.job, 60)
                generate(self.request, self.job / 'paired-results.json', self.job / 'progress.json')
                finish(self.job)
                self.assertEqual(counts['generations'], expected)
                self.assertEqual(execution.verify_accounting(self.job)['oracle_applications'], expected * 2)
                begin(self.job, 60)
                generate(self.request, self.job / 'paired-results.json', self.job / 'progress.json')
                finish(self.job)
                self.assertEqual(counts['generations'], expected)
                self.assertEqual(counts['loads'], 2)
                self.assertEqual(counts['base_calls'], sum(c.startswith('base-') for c in self.request['conditions']) * 2)
                self.assertEqual(source_gate.call_count, 3)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)

    def test_split_mixing_is_rejected_without_opening_holdout(self):
        path = self.pack.parent / 'cases.json'
        cases = json.loads(path.read_text())
        cases[0]['oracles']['functional'] = 'beta--functional'
        from weight_space_lab.tasks import validate_generation_cases
        with self.assertRaisesRegex(ValueError, 'named split'):
            validate_generation_cases(cases, load_task_pack(self.pack))


if __name__ == '__main__':
    unittest.main()
