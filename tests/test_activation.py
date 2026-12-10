import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tool.activation import trace_request


class TracePlanTests(unittest.TestCase):
    def setUp(self):
        from tool.ablation import intervention_plan
        self.source = {'ablation_plan': intervention_plan(4, {'layers': [1,2], 'grouping': 'together', 'values': [0]}),
                       'expected_input_token_ids': [10,11,12]}
        self.parent = {'results': {'base': {'generated_token_ids': [20,21]}, 'adapter': {'generated_token_ids': [30,31]}}}

    def test_shared_exact_prefix_and_position_plan(self):
        with patch('tool.activation.carry_ablation', return_value=copy.deepcopy(self.source)):
            r = trace_request(self.parent, {}, {'capture_layers': [2,1], 'last_tokens': 2, 'continuation': 'base', 'continuation_tokens': 1})
        self.assertEqual(r['kind'], 'trace')
        self.assertEqual(r['trace_plan']['input_token_ids'], [10,11,12,20])
        self.assertEqual(r['trace_plan']['positions'], [2,3])
        self.assertEqual(r['trace_plan']['capture_layers'], [1,2])
        self.assertEqual(self.source['expected_input_token_ids'], [10,11,12])

    def test_invalid_or_unbounded_capture_rejected(self):
        for spec in ({'last_tokens': 33}, {'capture_layers': [4]}, {'capture_layers': [True]},
                     {'capture_layers': []}, {'continuation': 'base', 'continuation_tokens': 0},
                     {'continuation': 'base', 'continuation_tokens': 3}, {'continuation_tokens': 1}, {'unexpected': 1}):
            with self.subTest(spec=spec), patch('tool.activation.carry_ablation', return_value=copy.deepcopy(self.source)), self.assertRaises(ValueError):
                trace_request(self.parent, {}, spec)


class LocalNNsightTests(unittest.TestCase):
    def test_saved_adapters_capture_and_restore_parent(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from tool.candidate_trace import run_capture
        torch.manual_seed(19)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=128, attn_implementation='eager'))
        config = LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj', 'down_proj'], init_lora_weights=False)
        model = get_peft_model(model, config, adapter_name='parent').eval()
        model.add_adapter('candidate', config)
        inputs = {'input_ids': torch.tensor([[1, 2, 3, 4]]), 'attention_mask': torch.ones((1, 4), dtype=torch.long)}
        def select(label):
            model.set_adapter(label)
            model.requires_grad_(False)
            model.eval()
        sources = {}
        with torch.inference_mode():
            for label in ('parent', 'candidate'):
                select(label)
                sources[label] = {'candidate_id': label, 'first_token_id': int(model(**inputs).logits[0, -1].argmax())}
        before = {n: t.detach().clone() for n, t in model.state_dict().items()}
        request = {'trace_plan': {'sources': sources, 'capture_layers': [0, 1], 'positions': [2, 3],
                   'input_token_ids': [1, 2, 3, 4], 'tolerance': {'atol': .001, 'rtol': .001}, 'top_k': 5}}
        class Tokenizer:
            def decode(self, ids): return str(ids)
        with tempfile.TemporaryDirectory() as tmp:
            report = run_capture(model, Tokenizer(), inputs, request, select, lambda _: None, Path(tmp) / 'trace.json')
            self.assertEqual(report['status'], 'complete')
            self.assertTrue(all(c['passed'] for c in report['controls'].values()))
            self.assertEqual(model.active_adapter, 'parent')
            self.assertEqual(len(report['rows']), 6)
            self.assertTrue(any(max(r['delta_l2']) > 0 for r in report['rows']))
            self.assertEqual(report['labels'], {'parent': 'parent', 'candidate': 'candidate'})
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, before[name]), name)
        with tempfile.TemporaryDirectory() as tmp, patch('tool.activation.capture', return_value=({}, torch.full((1, 32), 999.))):
            output = Path(tmp) / 'trace.json'
            with self.assertRaisesRegex(ValueError, 'control failed'):
                run_capture(model, Tokenizer(), inputs, request, select, lambda _: None, output)
            self.assertEqual(model.active_adapter, 'parent')
            failed = json.loads(output.read_text())
            self.assertEqual(failed['status'], 'failed')
            self.assertNotIn('rows', failed)

    def test_real_qwen_peft_capture_unchanged_restored_and_shared_prefix(self):
        try:
            import torch
            import nnsight
            from transformers import Qwen3Config, Qwen3ForCausalLM
            from peft import LoraConfig, get_peft_model
        except ImportError:
            self.skipTest('Optional trace/GPU packages are not installed')
        from tool.activation import run_trace
        torch.manual_seed(7)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=128, attn_implementation='eager'))
        model = get_peft_model(model, LoraConfig(r=2,lora_alpha=2, target_modules=['q_proj','up_proj'], init_lora_weights=False)).eval()
        inputs = {'input_ids': torch.tensor([[1,2,3,4]]), 'attention_mask': torch.ones((1,4),dtype=torch.long)}
        with torch.inference_mode(): expected = int(model(**inputs).logits[0,-1].argmax())
        from tool.ablation import intervention_plan
        p = intervention_plan(2, {'layers': [0], 'grouping': 'together', 'operation': 'disable'})
        request = {'trace_plan': {'capture_layers': [0,1], 'positions': [2,3], 'input_token_ids':[1,2,3,4],
                     'continuation_tokens':0, 'tolerance':{'atol':.001,'rtol':.001}, 'case': p['groups'][0], 'top_k':5},
                   'expected_input_token_ids':[1,2,3,4], 'expected_sources':{'base':'test'},
                   'expected_adapter_content_sha256':'test', 'expected_rendered_prompt_sha256':'test',
                   'expected_full_adapter_token_ids':[expected]}
        class Tokenizer:
            def decode(self, ids): return ','.join(map(str,ids))
        before = {n:t.detach().clone() for n,t in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            result=run_trace(model,Tokenizer(),inputs,request,lambda _:None,Path(tmp)/'trace.json')
            saved=json.loads((Path(tmp)/'trace.json').read_text())
        self.assertEqual(saved['status'],'complete')
        self.assertTrue(all(c['passed'] for c in result['controls'].values()))
        self.assertEqual(len(result['rows']),6)
        self.assertEqual(result['tokens'][0]['token_id'],3)
        self.assertTrue(any(max(r['delta_l2'])>0 for r in result['rows']))
        for name,value in model.state_dict().items(): self.assertTrue(torch.equal(value,before[name]),name)
        # A compatibility mismatch must abort before candidate interpretation.
        from tool.ablation import AdapterScales
        with tempfile.TemporaryDirectory() as tmp, patch('tool.activation.capture', return_value=({}, torch.full((1,32),999.0))):
            output=Path(tmp)/'failed.json'
            with self.assertRaisesRegex(ValueError, 'compatibility control failed'):
                run_trace(model,Tokenizer(),inputs,request,lambda _:None,output)
            failed=json.loads(output.read_text())
            self.assertEqual(failed['status'],'failed')
            self.assertFalse(failed['controls']['unchanged_trace_matches_plain']['passed'])
            self.assertNotIn('rows',failed)
            self.assertTrue(failed['scales_restored'])
        AdapterScales(model).assert_restored()
        for name,value in model.state_dict().items(): self.assertTrue(torch.equal(value,before[name]),name)
