import unittest
from tool.ablation import intervention_plan,AdapterScales

class ProjectionSelectorTests(unittest.TestCase):
    def test_exact_projection_selection_and_restoration(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from peft import LoraConfig,get_peft_model
        config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=8)
        model=get_peft_model(Qwen3ForCausalLM(config),LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','down_proj'],task_type='CAUSAL_LM')).eval()
        scales=AdapterScales(model)
        plan=intervention_plan(2,{'layers':[1],'projections':['q_proj'],'modules':'all','grouping':'together','values':[0.]})
        self.assertEqual(plan['groups'][0]['projections'],['q_proj'])
        with scales.scaled([1],0.,projections=['q_proj']) as affected:
            self.assertEqual(len(affected),1);self.assertTrue(affected[0].endswith('.q_proj'))
            for name,layer,module,original in scales.modules:
                for adapter,value in original.items():
                    expected=0. if layer==1 and name.endswith('.q_proj') else value
                    self.assertEqual(module.scaling[adapter],expected)
        scales.assert_restored()
        with self.assertRaises(ValueError):intervention_plan(2,{'layers':[1],'projections':['not_a_projection']})

if __name__=='__main__':unittest.main()
