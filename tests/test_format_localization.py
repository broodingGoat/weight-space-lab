import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from tool.format_localization import capture_outputs, patch_prompt, token_measure


class FormatLocalizationTests(unittest.TestCase):
    def test_ui_handoff_keeps_provider_identity_without_credentials(self):
        from tool.server import Lab
        from tool.core import atomic_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); run = root / ('a'*32); run.mkdir()
            atomic_json(run/'run.json', {'id':run.name, 'status':'complete', 'kind':'format-localization'})
            atomic_json(run/'request.json', {'kind':'format-localization','task':{},'config':{},'format_plan':{}})
            atomic_json(run/'programmer-handoff.json', {'session_id':'format-test','scope':'tuning only'})
            turn = root/'programmer-sessions/format-test/turn-001'; turn.mkdir(parents=True)
            atomic_json(turn/'receipt.json', {'model':'gpt-6-astra','status':'completed','response_id':'provider-private-id','program_sha256':'program-hash'})
            (turn/'program.py').write_text("print('<script>plain text</script>')")
            lab = SimpleNamespace(run_directory=lambda _:run, runs=root, active=None)
            result = Lab.get_run(lab, run.name)['format_handoff']
            self.assertEqual(result['turns'][0]['model'], 'gpt-6-astra')
            self.assertIn('<script>', result['turns'][0]['code'])
            self.assertNotIn('response_id', result['turns'][0])
            atomic_json(run/'programmer-handoff.json', {'session_id':'../../elsewhere'})
            with self.assertRaisesRegex(ValueError, 'session identity'):
                Lab.get_run(lab, run.name)

    def test_real_qwen_base_patch_scale_switch_and_restoration(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from tool.ablation import AdapterScales
        torch.manual_seed(73)
        model = get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, attn_implementation='eager')),
            LoraConfig(r=2, lora_alpha=8, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
                       init_lora_weights=False)).eval()
        inputs = {'input_ids': torch.tensor([[1,2,3,4]])}
        blocks = model.get_base_model().model.layers
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        with torch.inference_mode():
            parent = model(**inputs, use_cache=False).logits
            donor = {}
            with model.disable_adapter(), capture_outputs(dict(enumerate(blocks)), donor):
                base = model(**inputs, use_cache=False).logits
            self.assertFalse(torch.allclose(parent, base))
            with patch_prompt(blocks[-1], donor[1], 4):
                patched = model(**inputs, use_cache=False).logits
            self.assertTrue(torch.allclose(base, patched, atol=1e-6))
            self.assertTrue(torch.equal(parent, model(**inputs, use_cache=False).logits))
            scales = AdapterScales(model)
            with scales.scaled([0], 0., projections=['q_proj']):
                changed = model(**inputs, use_cache=False).logits
            self.assertFalse(torch.equal(changed, parent))
            scales.assert_restored()
            with self.assertRaisesRegex(RuntimeError, 'failure'):
                with patch_prompt(blocks[0], donor[0], 4):
                    raise RuntimeError('failure')
            self.assertTrue(torch.equal(parent, model(**inputs, use_cache=False).logits))
        self.assertEqual(len(blocks[0]._forward_hooks), 0)
        self.assertEqual(len(blocks[-1]._forward_hooks), 0)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)

    def test_patch_preserves_tuple_and_does_not_supply_answer_positions(self):
        import torch
        class TupleModule(torch.nn.Module):
            def forward(self, value): return value * 2, 'untouched'
        module = TupleModule()
        value = torch.ones(1, 5, 3)
        donor = torch.zeros(1, 3, 3)
        with patch_prompt(module, donor, 3):
            result, extra = module(value)
            self.assertEqual(extra, 'untouched')
            self.assertTrue(torch.equal(result[:, :3], donor))
            self.assertTrue(torch.equal(result[:, 3:], value[:, 3:] * 2))
            with self.assertRaisesRegex(ValueError, 'complete shared prompt'):
                module(value[:, :1])
        self.assertTrue(torch.equal(module(value)[0], value * 2))

    def test_metric_uses_full_vocabulary_and_is_not_format_success(self):
        import torch
        p = torch.tensor([.1, .2, .3, .4])
        result = token_measure(p.log(), [0,1], [2])
        self.assertAlmostEqual(result['fence_first_probability'], .3, places=6)
        self.assertAlmostEqual(result['fence_minus_bare_log_odds'], 0., places=6)
        self.assertEqual(result['argmax_id'], 3)
        self.assertFalse(result['argmax_is_fence_start'])


if __name__ == '__main__':
    unittest.main()
