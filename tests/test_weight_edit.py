import json
import tempfile
import unittest
from pathlib import Path

from tool.weight_edit import create
from tool.core import digest


class PersistentWeightEditTests(unittest.TestCase):
    def test_real_peft_saved_tensor_edit_reload_matches_temporary_intervention(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from peft import LoraConfig,get_peft_model,PeftModel
        from safetensors.torch import load_file
        from tool.ablation import AdapterScales
        torch.set_num_threads(2);torch.manual_seed(123)
        config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=4,
                           num_attention_heads=2,num_key_value_heads=1,head_dim=8)
        original=get_peft_model(Qwen3ForCausalLM(config),LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','down_proj'],task_type='CAUSAL_LM')).eval()
        with torch.no_grad():
            for name,p in original.named_parameters():
                if 'lora_B' in name:p.normal_(std=.2)
        inputs={'input_ids':torch.tensor([[1,2,3]])};base_state={k:v.clone() for k,v in original.get_base_model().state_dict().items() if 'lora_' not in k}
        # Fresh base must come from pre-adapter weights, not a second random init.
        base=Qwen3ForCausalLM(config);mapped={k.replace('.base_layer',''):v for k,v in base_state.items()};base.load_state_dict(mapped)
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';dest=Path(tmp)/'edit';original.save_pretrained(source)
            before=digest((source/'adapter_model.safetensors').read_bytes())
            spec={'schema_version':1,'operator':'zero_lora_B','category':'programmed_edit','layers':[1,2],'modules':'all','fit_parameters':False}
            report=create(source,dest,spec)
            self.assertEqual(report['selected_tensor_count'],4)
            self.assertGreater(report['changed_nonzero_elements'],0)
            self.assertEqual(before,digest((source/'adapter_model.safetensors').read_bytes()))
            tensors=load_file(dest/'adapter_model.safetensors')
            self.assertTrue(all(torch.count_nonzero(tensors[k])==0 for k in report['selected_tensors']))
            with torch.inference_mode():
                full=original(**inputs).logits
                scales=AdapterScales(original)
                with scales.disabled([1,2]):temporary=original(**inputs).logits
                restored=original(**inputs).logits
                edited=PeftModel.from_pretrained(base,str(dest),is_trainable=False).eval()(**inputs).logits
            self.assertFalse(torch.equal(full,temporary))
            torch.testing.assert_close(full,restored,atol=0,rtol=0)
            torch.testing.assert_close(temporary,edited,atol=0,rtol=0)
            with self.assertRaisesRegex(ValueError,'must not exist'):create(source,dest,spec)
            with self.assertRaisesRegex(ValueError,'separate directories'):create(source,source/'bad',spec)
            with self.assertRaisesRegex(ValueError,'no adapter tensors'):create(source,Path(tmp)/'missing',{**spec,'layers':[99]})


if __name__=='__main__':unittest.main()
