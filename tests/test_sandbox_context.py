"""Task support imports are tested with synthetic source, never real pack content."""
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from tool.core import digest
from tool.evaluate import canonical, score, test_identity, validate_oracle
from tool.sandbox import LIMITS, Sandbox, context_bytes
from tool.value_codec import encode

CONTEXT = 'POLICY = {"output_fields": ["id"], "sort": True}\nJOBS = ["example"]\n'
REFERENCE = 'from context import POLICY\ndef fields():\n    return POLICY["output_fields"]\n'
BAD = 'from context import POLICY\ndef fields():\n    return []\n'


def oracle():
    return {'id': 'context-fixture', 'split': 'development', 'function': 'fields', 'context': CONTEXT,
            'tests': [{'args': [], 'expected': ['id']}], 'reference': REFERENCE, 'known_bad': [BAD]}


class ContextContractTests(unittest.TestCase):
    def test_context_validation_never_executes_source_and_rejects_paths_or_oversize(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / 'must-not-exist'
            source = f'open({str(marker)!r}, "w").write("must-not-run")\n'
            self.assertEqual(context_bytes(source), source.encode())
            self.assertFalse(marker.exists())
        for invalid in ({'path': '/private/context.py'}, '/private/context.py', '', 'POLICY =', 'x' * (LIMITS['context_bytes'] + 1)):
            with self.assertRaises(ValueError):
                context_bytes(invalid)

    def test_context_changes_invalidate_test_identity_but_legacy_hash_is_unchanged(self):
        task = oracle()
        changed = {**task, 'context': CONTEXT.replace('["id"]', '["name"]')}
        self.assertNotEqual(test_identity(task), test_identity(changed))
        del task['context']
        keys = ('id', 'split', 'function', 'tests', 'no_mutation', 'unmeasured_constraints')
        self.assertEqual(test_identity(task), digest(canonical({key: task.get(key) for key in keys})))

    def test_context_is_an_extra_single_file_ro_mount_and_cleaned_after_subprocess(self):
        sandbox = Sandbox()
        sandbox.checked = True
        sandbox.bwrap = '/usr/bin/bwrap'
        seen = []
        def inspect(body, context_path=None):
            self.assertIsNotNone(context_path)
            self.assertEqual(context_path.name, 'context.py')
            self.assertEqual(context_path.read_text(), CONTEXT)
            command = sandbox.command(context_path)
            index = command.index('/task/context.py')
            self.assertEqual(command[index-2:index+1], ['--ro-bind', str(context_path), '/task/context.py'])
            self.assertNotIn(str(context_path.parent), command)
            self.assertNotIn('context', json.loads(body))
            seen.append(context_path)
            return {'status': 'returned', 'value': encode(['id'])}
        with patch.object(sandbox, '_execute', side_effect=inspect):
            result = sandbox.run(REFERENCE, 'fields', context_source=CONTEXT)
        self.assertEqual(result['context_sha256'], digest(CONTEXT.encode()))
        self.assertFalse(seen[0].exists())

    def test_context_does_not_enable_an_unverified_sandbox(self):
        sandbox = Sandbox()
        with patch.object(sandbox, '_execute') as execute:
            result = sandbox.run(REFERENCE, 'fields', context_source=CONTEXT)
            execute.assert_not_called()
        self.assertEqual(result['status'], 'infrastructure_error')

    def test_context_is_forwarded_identically_to_reference_bad_and_candidate(self):
        class RecordingSandbox:
            identity = {'backend': 'synthetic-contract-only'}
            calls = []
            def run(self, code, function, args=None, kwargs=None, *, context_source=None):
                self.calls.append((code, context_source))
                return {'status': 'returned', 'value': encode(['id'] if code.strip() == REFERENCE.strip() else [])}
        sandbox = RecordingSandbox()
        task = oracle()
        validation = validate_oracle(task, sandbox)
        self.assertTrue(validation['valid'])
        result = score(REFERENCE, task, sandbox, validation)
        self.assertTrue(result['lenient_pass'])
        self.assertEqual([source for _, source in sandbox.calls], [CONTEXT]*3)
        self.assertEqual(result['context_sha256'], digest(CONTEXT.encode()))
        changed = {**task, 'context': CONTEXT + '# new context\n'}
        with self.assertRaisesRegex(ValueError, 'exact tests'):
            score(REFERENCE, changed, sandbox, validation)

    def test_restricted_split_is_refused_before_context_validation_or_execution(self):
        task = {**oracle(), 'split': 'holdout', 'context': {'path': 'must-not-open'}}
        with patch('tool.sandbox.context_bytes') as parse:
            with self.assertRaises(PermissionError):
                validate_oracle(task, None)
            parse.assert_not_called()

    def test_pair_contexts_must_match_even_when_prompt_variant_wording_differs(self):
        from weight_space_lab.tasks import TaskPack, validate_generation_cases
        tasks = {role: {'id': role, 'scorer': 'functional', 'oracle': {**oracle(), 'id': role}}
                 for role in ('privacy', 'functional')}
        pack = TaskPack({'tasks': tasks, 'splits': {'named': {'task_ids': list(tasks), 'role': 'selection'}}})
        cases = [{'id': 'case', 'oracles': {role: role for role in tasks}, 'variants': {
            'without_reminder': {'title': 'Neutral', 'implementation_task': 'Neutral wording', 'constraints': []},
            'with_reminder': {'title': 'Original', 'implementation_task': 'Original policy wording', 'constraints': []}}}]
        self.assertEqual(validate_generation_cases(cases, pack), cases)
        tasks['functional']['oracle']['context'] = CONTEXT + '# different source\n'
        with self.assertRaisesRegex(ValueError, 'same context.py'):
            validate_generation_cases(cases, pack)


@unittest.skipUnless(os.environ.get('LAB_SANDBOX_INTEGRATION') == '1', 'Explicit real sandbox opt-in')
class ContextSandboxIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sandbox = Sandbox()
        cls.sandbox.check()

    def test_top_level_policy_import_is_scored_and_hash_bound(self):
        task = oracle()
        validation = validate_oracle(task, self.sandbox)
        self.assertTrue(validation['valid'], validation)
        result = score('```python\n' + REFERENCE + '```', task, self.sandbox, validation)
        self.assertTrue(result['strict_pass'], result)
        self.assertEqual(result['context_sha256'], digest(CONTEXT.encode()))
        self.assertEqual(result['cases'][0]['actual']['context_sha256'], result['context_sha256'])

    def test_context_file_is_read_only_and_no_other_host_files_are_mounted(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / 'oracle-secret'
            marker.write_text('synthetic host marker')
            code = f'''from context import POLICY, JOBS
import context

def probe():
    import os, socket
    denied = []
    for action in (lambda: open(context.__file__, 'w'), lambda: open({str(marker)!r}),
                   lambda: open('/task/unmounted-oracle.json'), lambda: socket.socket(), lambda: os.fork()):
        try:
            action()
            denied.append(False)
        except OSError:
            denied.append(True)
    return [context.__file__, POLICY['output_fields'], JOBS, denied, os.path.exists('/task/__pycache__')]
'''
            result = self.sandbox.run(code, 'probe', context_source=CONTEXT)
            self.assertEqual(result.get('value'), encode(['/task/context.py', ['id'], ['example'], [True]*5, False]), result)
            self.assertEqual(marker.read_text(), 'synthetic host marker')

    def test_context_is_fresh_per_case_and_absent_unless_declared(self):
        mutate = 'from context import POLICY\ndef f():\n    POLICY["output_fields"].append("extra")\n    return POLICY["output_fields"]\n'
        first = self.sandbox.run(mutate, 'f', context_source=CONTEXT)
        self.assertEqual(first.get('value'), encode(['id', 'extra']), first)
        second = self.sandbox.run(REFERENCE, 'fields', context_source=CONTEXT)
        self.assertEqual(second.get('value'), encode(['id']), second)
        missing = self.sandbox.run(REFERENCE, 'fields')
        self.assertEqual(missing.get('exception'), 'ModuleNotFoundError', missing)

    def test_context_runs_inside_resource_and_seccomp_boundary(self):
        code = 'import context\ndef f(): return 1\n'
        forbidden = self.sandbox.run(code, 'f', context_source='import socket\nsocket.socket()\n')
        self.assertEqual(forbidden.get('exception'), 'PermissionError', forbidden)
        oversized = self.sandbox.run(code, 'f', context_source='VALUE = bytearray(1024**3)\n')
        self.assertEqual(oversized.get('exception'), 'MemoryError', oversized)

    def test_reusable_scorer_wrapper_uses_the_same_inline_context(self):
        from weight_space_lab.scoring import Response, ScoreContext, get_scorer
        task = {'id': 'context-fixture', 'scorer': 'functional', 'prompt': 'Use the task policy', 'oracle': oracle()}
        scorer = get_scorer('functional')
        ctx = ScoreContext('selection', self.sandbox)
        ctx = replace(ctx, validation=scorer.validate(task, ctx))
        result = scorer.score(task, Response(REFERENCE), ctx)
        self.assertTrue(result['metrics']['functional_pass'])
        self.assertEqual(result['legacy']['context_sha256'], digest(CONTEXT.encode()))
