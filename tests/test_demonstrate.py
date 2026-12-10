import json
import tempfile
import unittest
from pathlib import Path

from tool.core import ConflictError, atomic_json, build_prompt, read_task, response_metrics, save_task


TASK = {"title": "Example", "implementation_task": "Implement add(a, b).", "constraints": ["Use Python."]}


class TaskFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "task.json"
        atomic_json(self.path, TASK)

    def test_save_uses_same_file_and_new_version(self):
        old = read_task(self.path)
        new = save_task(self.path, {**TASK, "implementation_task": "Implement multiply(a, b)."}, old["version"])
        self.assertNotEqual(old["version"], new["version"])
        self.assertEqual(json.loads(self.path.read_text()), new["task"])

    def test_stale_browser_cannot_overwrite_external_edit(self):
        old = read_task(self.path)
        external = {**TASK, "title": "VS Code edit"}
        atomic_json(self.path, external)
        with self.assertRaises(ConflictError):
            save_task(self.path, TASK, old["version"])
        self.assertEqual(read_task(self.path)["task"], external)

    def test_malformed_draft_preserves_file(self):
        old = read_task(self.path)
        with self.assertRaises(ValueError):
            save_task(self.path, {**TASK, "constraints": "not a list"}, old["version"])
        self.assertEqual(old, read_task(self.path))

    def test_both_prompt_fields_are_preserved(self):
        prompt = build_prompt(TASK)
        self.assertIn(TASK["implementation_task"], prompt)
        self.assertIn("- Use Python.", prompt)


class InspectionTests(unittest.TestCase):
    def test_valid_code_is_not_claimed_functionally_correct(self):
        result = response_metrics("```python\ndef add(a, b):\n    return 0\n```", [1, 2, 3])
        self.assertEqual(result["syntax"], "valid")
        self.assertEqual(result["functions"], ["add"])
        self.assertEqual(result["functional_tests"], "not_run")

    def test_multiple_blocks_are_not_silently_accepted(self):
        result = response_metrics("```python\nx=1\n```\n```python\ny=2\n```", [])
        self.assertEqual(result["format"], "format_mismatch")
        self.assertIsNone(result["code"])

    def test_repeated_fourgrams(self):
        result = response_metrics("hello", [1] * 7)
        self.assertEqual(result["repeated_token_4gram_fraction"], 0.75)


class GenerationProfileTests(unittest.TestCase):
    def test_saved_sampling_defaults_cannot_override_greedy_profile(self):
        try:
            from transformers import GenerationConfig
            from transformers.generation.utils import GenerationMixin
        except ImportError:
            self.skipTest("Optional Transformers dependency not installed")
        from types import SimpleNamespace
        from tool.worker import generation_options

        model = SimpleNamespace(generation_config=GenerationConfig(do_sample=True, temperature=0.6, top_k=20, top_p=0.95))
        tokenizer = SimpleNamespace(eos_token_id=151645, pad_token_id=None)
        options = generation_options({"generation": {"max_new_tokens": 512}}, tokenizer)
        effective, _ = GenerationMixin._prepare_generation_config(model, **options)
        self.assertFalse(effective.do_sample)
        self.assertEqual(effective.max_new_tokens, 512)
        self.assertEqual(effective.repetition_penalty, 1.0)


if __name__ == "__main__":
    unittest.main()
