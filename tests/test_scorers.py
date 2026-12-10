import copy
import os
import unittest
from dataclasses import replace

from tool.value_codec import encode
from weight_space_lab.scoring import REGISTRY, Response, ScoreContext, get_scorer


def functional_task():
    return {"id": "addition", "scorer": "functional", "prompt": "Add two values",
            "oracle": {"id": "addition", "split": "development", "function": "add",
                       "tests": [{"args": [2, 3], "expected": 5}, {"args": [-1, 1], "expected": 0}],
                       "reference": "def add(a,b): return a + b", "known_bad": ["def add(a,b): return 0"]}}


class FakeSandbox:
    """Deterministic protocol fixture; never executes Python or claims containment."""
    checked = True
    identity = {"backend": "unit-fixture-no-execution"}
    def run(self, code, function, args=None, kwargs=None):
        value = sum(args) if "return a + b" in code else 0
        return {"status": "returned", "value": encode(value), "args_after": encode(args or []), "kwargs_after": encode(kwargs or {})}


class ScorerContractTests(unittest.TestCase):
    def test_only_two_existing_scorers_are_available(self):
        self.assertEqual(set(REGISTRY), {"diagnostic", "functional"})
        with self.assertRaises(ValueError):
            get_scorer("judge")

    def test_functional_adapter_preserves_legacy_results_and_distinguishes_strict(self):
        from tool.evaluate import score
        task = functional_task()
        scorer = get_scorer("functional")
        ctx = ScoreContext("selection", FakeSandbox())
        validation = scorer.validate(task, ctx)
        ctx = replace(ctx, validation=validation)
        good = "```python\ndef add(a,b): return a + b\n```"
        wrapped = scorer.score(task, Response(good), ctx)
        legacy = score(good, task["oracle"], ctx.sandbox, validation["details"])
        self.assertEqual(wrapped["legacy"], legacy)
        self.assertTrue(wrapped["metrics"]["strict_pass"])
        bare = scorer.score(task, Response(task["oracle"]["reference"]), ctx)
        self.assertTrue(bare["metrics"]["functional_pass"])
        self.assertFalse(bare["metrics"]["strict_pass"])
        bad = copy.deepcopy(task)
        bad["oracle"]["known_bad"] = [bad["oracle"]["reference"]]
        with self.assertRaisesRegex(ValueError, "fixtures"):
            scorer.validate(bad, ctx)

    def test_scoring_requires_exact_current_fixture_receipt_and_refuses_restricted_role(self):
        task = functional_task()
        scorer = get_scorer("functional")
        ctx = ScoreContext("check", FakeSandbox())
        with self.assertRaisesRegex(ValueError, "validation"):
            scorer.score(task, Response("x"), ctx)
        validation = scorer.validate(task, ctx)
        changed = copy.deepcopy(task)
        changed["prompt"] = "Changed content"
        with self.assertRaisesRegex(ValueError, "stale"):
            scorer.score(changed, Response("x"), replace(ctx, validation=validation))
        with self.assertRaises(PermissionError):
            scorer.score(task, Response("x"), ScoreContext("holdout"))

    def test_diagnostics_never_claim_functional_correctness_and_validate_bad_labels(self):
        from weight_space_lab.tasks import load_task_pack
        from pathlib import Path
        pack = load_task_pack(Path("examples/toy-task-pack/pack.toml"))
        task = pack.task("format-a")
        scorer = get_scorer("diagnostic")
        ctx = ScoreContext("selection")
        validation = scorer.validate(task, ctx)
        result = scorer.score(task, Response("```python\ndef identity(x): return 0\n```"), replace(ctx, validation=validation))
        self.assertTrue(result["metrics"]["syntax_pass"])
        self.assertIsNone(result["metrics"]["functional_pass"])
        self.assertIsNone(result["metrics"]["strict_pass"])
        task = copy.deepcopy(task)
        task["fixtures"]["known_bad"] = task["fixtures"]["known_good"]
        with self.assertRaisesRegex(ValueError, "mislabeled"):
            scorer.validate(task, ctx)


@unittest.skipUnless(os.environ.get("LAB_SCORER_INTEGRATION") == "1", "Explicit real sandbox opt-in")
class ScorerSandboxIntegrationTests(unittest.TestCase):
    def test_real_existing_sandbox_scores_reference_bare_and_wrong(self):
        from tool.sandbox import Sandbox
        sandbox = Sandbox()
        sandbox.check()
        scorer = get_scorer("functional")
        task = functional_task()
        ctx = ScoreContext("selection", sandbox)
        ctx = replace(ctx, validation=scorer.validate(task, ctx))
        strict = scorer.score(task, Response("```python\ndef add(a,b): return a + b\n```"), ctx)
        bare = scorer.score(task, Response("def add(a,b): return a + b"), ctx)
        wrong = scorer.score(task, Response("```python\ndef add(a,b): return 0\n```"), ctx)
        self.assertTrue(strict["metrics"]["strict_pass"])
        self.assertTrue(bare["metrics"]["functional_pass"])
        self.assertFalse(bare["metrics"]["strict_pass"])
        self.assertFalse(wrong["metrics"]["functional_pass"])
