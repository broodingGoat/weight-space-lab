"""Campaign limits are exercised with synthetic usage and no provider requests."""
import concurrent.futures
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tool import programmer_budget as budget
from tool.programmer_api import request_turn


def limits(**changes):
    value = {'model': 'gpt-6-astra', 'max_requests': 4, 'max_input_tokens': 1_000_000,
             'max_output_tokens': 100_000, 'max_usd': '100',
             'input_usd_per_million': '1', 'output_usd_per_million': '2'}
    return {**value, **changes}


class CampaignBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'campaign.json'

    def test_missing_ledger_never_initializes_or_calls_provider(self):
        with patch('tool.programmer_api.urllib.request.urlopen') as network:
            with self.assertRaisesRegex(ValueError, 'budget-file'):
                request_turn(Path(self.tmp.name) / 'session', 'fixture')
            network.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'Initialize'):
            budget.reserve(self.path, 'gpt-6-astra', 10, 10)
        self.assertFalse(self.path.exists())

    def test_unknown_call_stays_charged_across_restart_and_no_reset(self):
        budget.initialize(self.path, limits(max_requests=1))
        budget.reserve(self.path, 'gpt-6-astra', 100, 20)
        budget.settle(self.path, json.loads(self.path.read_text())['calls'][0]['id'], {'status': 'network_error_or_timeout'})
        self.assertEqual(budget.status(self.path)['input_tokens'], 100)
        with self.assertRaisesRegex(ValueError, 'exhausted'):
            budget.reserve(self.path, 'gpt-6-astra', 1, 1)
        with self.assertRaisesRegex(ValueError, 'never reset'):
            budget.initialize(self.path, limits())

    def test_usd_cap_and_token_cap_block_before_reservation(self):
        budget.initialize(self.path, limits(max_usd='0.0001'))
        with self.assertRaisesRegex(ValueError, 'exhausted'):
            budget.reserve(self.path, 'gpt-6-astra', 100, 20)
        self.assertEqual(budget.status(self.path)['requests'], 0)

    def test_concurrent_sessions_cannot_double_spend_last_request(self):
        budget.initialize(self.path, limits(max_requests=1))
        def reserve():
            try:
                return budget.reserve(self.path, 'gpt-6-astra', 10, 10)
            except ValueError:
                return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: reserve(), range(2)))
        self.assertEqual(sum(value is not None for value in results), 1)
        self.assertEqual(budget.status(self.path)['requests'], 1)

    def test_settlement_is_idempotent_and_usage_overrun_blocks(self):
        budget.initialize(self.path, limits())
        call = budget.reserve(self.path, 'gpt-6-astra', 100, 20)
        receipt = {'status': 'completed', 'response_id': 'resp_fixture', 'usage': {'input_tokens': 50, 'output_tokens': 10}}
        budget.settle(self.path, call, receipt)
        budget.settle(self.path, call, receipt)
        self.assertEqual(budget.status(self.path)['input_tokens'], 50)
        second = budget.reserve(self.path, 'gpt-6-astra', 1, 1)
        budget.settle(self.path, second, {'status': 'completed', 'usage': {'input_tokens': 9, 'output_tokens': 1}})
        self.assertTrue(budget.status(self.path)['blocked'])
        with self.assertRaisesRegex(ValueError, 'blocked'):
            budget.reserve(self.path, 'gpt-6-astra', 1, 1)

    def test_session_change_does_not_renew_request_budget(self):
        budget.initialize(self.path, limits(max_requests=1))
        class Reply:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self):
                return json.dumps({'id': 'resp_fixture', 'status': 'completed', 'model': 'gpt-6-astra',
                    'usage': {'input_tokens': 1, 'output_tokens': 1}, 'output': [{'type': 'message',
                    'content': [{'type': 'output_text', 'text': '```python\nprint(1)\n```'}]}]}).encode()
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'synthetic-key'}), patch('tool.programmer_api.urllib.request.urlopen', return_value=Reply()) as network:
            request_turn(Path(self.tmp.name) / 'session1', 'fixture', budget_file=self.path)
            with self.assertRaisesRegex(ValueError, 'exhausted'):
                request_turn(Path(self.tmp.name) / 'session2', 'fixture', budget_file=self.path)
            self.assertEqual(network.call_count, 1)


class RuntimeBudgetTests(unittest.TestCase):
    def test_cancel_resume_and_crash_do_not_renew_time(self):
        from tool.job_budget import begin, finish
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('tool.job_budget.time.time', return_value=100):
                self.assertEqual(begin(root, 60), 60)
            with patch('tool.job_budget.time.time', return_value=120):
                finish(root)
            with patch('tool.job_budget.time.time', return_value=1000):
                self.assertEqual(begin(root, 60), 40)
            with patch('tool.job_budget.time.time', return_value=1020):
                self.assertEqual(begin(root, 60), 20)
            with patch('tool.job_budget.time.time', return_value=1050):
                with self.assertRaisesRegex(ValueError, 'exhausted'):
                    begin(root, 60)
