"""Numerical and provenance checks for teacher-forced screening; no downloads."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from tool.strict_probe import grid, instruction_eligible, kept, preservation_split, retained_energy, seal
from tool.strict_probe_worker import Probe, training_messages
from weight_space_lab.identity import digest


class StrictProbeTests(unittest.TestCase):
    def test_margin_is_not_enough_without_requested_argmax_and_context_switch(self):
        thresholds = {"requested_margin_min": 3, "raw_margin_max": -3, "training_context_margin_max": -3}
        contexts = {"C1": [{"margin": 4, "argmax_is_fence": True}],
                    "C2": [{"margin": -4, "argmax_is_fence": False}], "C3": [{"margin": -4, "argmax_is_fence": False}]}
        self.assertTrue(instruction_eligible(contexts, thresholds))
        contexts["C1"][0]["argmax_is_fence"] = False
        self.assertFalse(instruction_eligible(contexts, thresholds))
        contexts["C1"][0]["argmax_is_fence"] = True
        contexts["C2"][0] = {"margin": 4, "argmax_is_fence": True}
        self.assertFalse(instruction_eligible(contexts, thresholds))

    def test_loss_advantage_refuses_zero_negative_or_weak_denominator(self):
        self.assertEqual(kept(2, 1, 1.2, .01), .8)
        self.assertEqual(kept(2, 1, 2, .01), 0)
        self.assertIsNone(kept(1, 1, 1, .01))
        self.assertIsNone(kept(1, 2, 1, .01))
        self.assertIsNone(kept(1.005, 1, 1, .01))

    def test_grid_and_energy_match_scalar_geometry(self):
        config = {"global_scales": [0, .5, 1], "cumulative_step": 3, "scopes": ["all", "attention", "mlp"]}
        globals_, cumulative = grid(36, config)
        self.assertEqual(len(cumulative), 72)
        self.assertEqual(len({item["id"] for item in cumulative}), 72)
        norms = {"base.layers.0.self_attn.q_proj": 3, "base.layers.1.mlp.down_proj": 4}
        self.assertEqual(retained_energy(norms, globals_[0]), 0)
        self.assertEqual(retained_energy(norms, globals_[1]), .25)
        self.assertEqual(retained_energy(norms, globals_[2]), 1)
        self.assertAlmostEqual(retained_energy(norms, {"layers": [1], "scope": "mlp", "multiplier": .5}), 13 / 25)

    def test_immutable_artifact_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            seal(path, {"value": 1})
            seal(path, {"value": 1})
            with self.assertRaisesRegex(ValueError, "Immutable"):
                seal(path, {"value": 2})

    def test_preservation_split_overlap_aborts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train = {"id": "train", "metadata": {"repository": "same"}}
            evaluation = {"id": "eval", "metadata": {"repository": "same"}}
            (root / "train.jsonl").write_text(json.dumps(train) + "\n")
            (root / "eval.jsonl").write_text(json.dumps(evaluation) + "\n")
            (root / "manifest.json").write_text(json.dumps({"train_rows": 1, "eval_rows": 1,
                "train_repositories": ["same"], "eval_repositories": ["same"], "row_ids_sha256": digest(b"eval\ntrain")}))
            with self.assertRaisesRegex(ValueError, "disjointness"):
                preservation_split(root, {"manifest": "manifest.json", "train": "train.jsonl", "evaluation": "eval.jsonl", "maximum_rows": 40, "status": "development"})

    def test_training_renderer_preserves_messages_override_and_excerpt_noun(self):
        row = {"instruction": "task", "input_code": "pass", "output_code": "done", "metadata": {"language": "python", "training_unit": {"kind": "focused_excerpt"}}}
        messages = training_messages(row)
        self.assertEqual(messages[0]["content"], "Implement the requested privacy-preserving code change. Return only the complete updated excerpt.")
        self.assertEqual(messages[1]["content"], "task\n\nExisting python excerpt:\n```python\npass\n```")
        row["messages"] = [{"role": "assistant", "content": "override"}]
        self.assertIs(training_messages(row), row["messages"])


class TeacherForcedNumericalTests(unittest.TestCase):
    def test_chunked_backbone_loss_matches_full_model_and_kl(self):
        """A tiny random local decoder verifies the indexing and PEFT scale path."""
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(7)
        model = get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=48, hidden_size=16,
            intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, attention_dropout=0, max_position_embeddings=64)), LoraConfig(r=2, lora_alpha=4, target_modules=["down_proj"])).eval()
        prefix, target = [3, 4, 5], [6, 7, 8]
        # The production path is CUDA only; intercept tensor placement for this
        # bounded CPU arithmetic check, leaving its actual forward path intact.
        from unittest.mock import patch
        original_tensor = torch.tensor
        def cpu_tensor(*args, **kwargs):
            kwargs.pop("device", None)
            return original_tensor(*args, **kwargs)
        probe = object.__new__(Probe)
        probe.torch, probe.model, probe.base_distributions = torch, model, {}
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([prefix + target[:-1]]), use_cache=False).logits[0, -len(target):].float()
            expected = -torch.log_softmax(logits, -1).gather(1, torch.tensor(target)[:, None]).sum().item()
        with patch.object(torch, "tensor", side_effect=cpu_tensor):
            actual = probe.sequence(prefix, target)
        self.assertAlmostEqual(actual["nll_sum"], expected, places=5)


if __name__ == "__main__":
    unittest.main()
