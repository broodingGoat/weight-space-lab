import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tool.core import atomic_json, read_task
from tool.locate import carry_forward, inspect_adapter
from tool.server import Lab


class LocateCarryForwardTests(unittest.TestCase):
    def setUp(self):
        self.task = {"title": "Frozen task", "implementation_task": "Implement add(a,b).", "constraints": ["Python"]}
        self.result = {"generation_profile_verified": True, "input_token_ids": [11, 22],
                       "rendered_prompt_sha256": "prompt", "source": {"content_sha256": "source"},
                       "generation_config": {"do_sample": False}, "versions": {"torch": "test"},
                       "python": "test", "gpu": "test"}
        self.parent = {"id": "a" * 32, "status": "complete",
                       "results": {role: copy.deepcopy(self.result) for role in ("base", "inherited")}}
        self.request = {"task": self.task, "task_version": "frozen", "config_sha256": "config",
                        "config": {"models": {"base": {"path": "/base"}, "inherited": {"path": "/merged"}}}}

    def test_exact_input_and_config_are_carried_without_mutating_parent(self):
        original = copy.deepcopy(self.request)
        next_request = carry_forward(self.parent, self.request, "/adapter")
        self.assertEqual(next_request["task"], self.task)
        self.assertEqual(next_request["expected_input_token_ids"], [11, 22])
        self.assertEqual(next_request["execution_roles"], ["adapter"])
        self.assertEqual(set(next_request["reuse_from"]), {"base", "inherited"})
        self.assertEqual(self.request, original)
        next_request["task"]["title"] = "Different"
        self.assertEqual(self.task["title"], "Frozen task")

    def test_smoke_runs_are_rejected(self):
        self.parent["results"]["base"].pop("generation_profile_verified")
        with self.assertRaisesRegex(ValueError, "smoke"):
            carry_forward(self.parent, self.request, "/adapter")

    def test_mismatched_inputs_are_rejected(self):
        self.parent["results"]["inherited"]["input_token_ids"] = [33]
        with self.assertRaisesRegex(ValueError, "matching inputs"):
            carry_forward(self.parent, self.request, "/adapter")

    def test_runtime_drift_is_rejected(self):
        self.parent["results"]["inherited"]["versions"] = {"torch": "different"}
        with self.assertRaisesRegex(ValueError, "runtime profiles"):
            carry_forward(self.parent, self.request, "/adapter")

    def test_locate_cannot_be_used_as_a_demonstration(self):
        self.parent["kind"] = "locate"
        with self.assertRaisesRegex(ValueError, "demonstration"):
            carry_forward(self.parent, self.request, "/adapter")

    def test_preview_uses_saved_task_even_after_live_file_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.toml"
            # Use the real config validator; these paths need not hold weights for this mocked inspection.
            example = Path(__file__).parents[1] / "config.example.toml"
            config_path.write_text(example.read_text())
            task_path = root / "task.json"
            atomic_json(task_path, {**self.task, "title": "Edited live task"})
            before = read_task(task_path)
            lab = Lab(config_path, task_path)
            saved = lab.runs / self.parent["id"]
            saved.mkdir()
            atomic_json(saved / "run.json", {k: v for k, v in self.parent.items() if k != "results"})
            atomic_json(saved / "request.json", self.request)
            for role, result in self.parent["results"].items():
                atomic_json(saved / f"{role}.json", result)
            with patch("tool.server.inspect_adapter", return_value={"modules": 1}):
                preview = lab.preview_locate(self.parent["id"])
            self.assertEqual(preview["task"]["title"], "Frozen task")
            self.assertEqual(preview["new_generations"], 1)
            self.assertEqual(read_task(task_path), before)


class AdapterCompatibilityTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("Optional GPU packages not installed")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.base, self.adapter = root / "base", root / "adapter"
        self.base.mkdir(); self.adapter.mkdir()
        self.base_config = {"model_id": "test/base", "revision": "pinned", "path": str(self.base)}
        atomic_json(self.adapter / "adapter_config.json", {
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": "test/base", "revision": "pinned"
        })
        save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(3, 4)}, self.base / "model.safetensors")
        self.key = "base_model.model.model.layers.0.self_attn.q_proj"
        self.save, self.torch = save_file, torch

    def write_adapter(self, output_size):
        self.save({self.key + ".lora_A.weight": self.torch.zeros(2, 4),
                   self.key + ".lora_B.weight": self.torch.zeros(output_size, 2)},
                  self.adapter / "adapter_model.safetensors")

    def test_header_inspection_accepts_matching_shapes_without_loading_model(self):
        self.write_adapter(3)
        self.assertEqual(inspect_adapter(self.adapter, self.base_config)["modules"], 1)

    def test_incompatible_adapter_shape_is_rejected(self):
        self.write_adapter(2)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            inspect_adapter(self.adapter, self.base_config)


if __name__ == "__main__":
    unittest.main()
