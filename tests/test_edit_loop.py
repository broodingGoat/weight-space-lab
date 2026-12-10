import tempfile,unittest
from pathlib import Path

from tool.edit_loop import accept,apply_edit,propose_next,validate_selector

class EditLoopTests(unittest.TestCase):
    def test_greedy_acceptance_requires_tuning_improvement_and_check_confirmation(self):
        best={'tuning':[2,1],'check':[3,2]}
        self.assertTrue(accept({'tuning':[3,1],'check':[3,2]},best))
        self.assertFalse(accept({'tuning':[3,1],'check':[2,2]},best))
        self.assertFalse(accept({'tuning':[2,1],'check':[6,6]},best))
        self.assertTrue(accept({'tuning':[2,2],'check':[3,2]},best))
        validate_selector([18],['q_proj','down_proj'])
        with self.assertRaises(ValueError):validate_selector([18],['unknown'])
        self.assertEqual([s['multiplier']for s in propose_next('strength','final')],[.5,.25,0.])
        self.assertEqual(len(propose_next('single','final')),6)

    def test_declared_schedule_uses_only_explicit_layers_and_projections(self):
        from tool.edit_loop import scheduled_proposals
        schedule = {'layers':[2,7], 'projections':['q_proj','down_proj'], 'multipliers':[0.25,0.5],
                    'grouping':'projection', 'max_candidates':4}
        proposals = propose_next('strength','custom-parent',schedule=schedule)
        self.assertEqual(len(proposals),4)
        self.assertEqual({tuple(p['layers']) for p in proposals},{(2,7)})
        self.assertEqual({tuple(p['projections']) for p in proposals},{('q_proj',),('down_proj',)})
        with self.assertRaisesRegex(ValueError,'limit'):
            scheduled_proposals({**schedule,'max_candidates':1}, 'parent')

    def test_scale_projection_and_unselected_tensor_preservation(self):
        import torch,json
        from safetensors.torch import save_file,load_file
        from tool.core import atomic_json
        torch.set_num_threads(2)
        a=torch.tensor([[1.,2.,0.],[0.,1.,1.]])
        b=torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
        prefix='base_model.model.model.layers.18.mlp.down_proj'
        other='base_model.model.model.layers.18.self_attn.q_proj'
        weights={prefix+'.lora_A.weight':a,prefix+'.lora_B.weight':b,other+'.lora_A.weight':a.clone(),other+'.lora_B.weight':b.clone()}
        norms={prefix:float((b@a).norm()),other:float((b@a).norm())}
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();save_file(weights,source/'adapter_model.safetensors')
            atomic_json(source/'adapter_config.json',{'peft_type':'LORA','r':2,'lora_alpha':2})
            scaled=apply_edit(source,root/'scale',{'operator':'scale_lora_B','layers':[18],'projections':['down_proj'],'multiplier':.5},norms,norms)
            self.assertAlmostEqual(scaled['fraction_of_adapter_retained'],.625)
            t=load_file(root/'scale/adapter_model.safetensors');torch.testing.assert_close(t[other+'.lora_B.weight'],b)
            self.assertEqual(scaled['changed_tensor_count'],1)
            projected=apply_edit(source,root/'project',{'operator':'project_lora_B','layers':[18],'projections':['down_proj']},norms,norms,{18:torch.tensor([1.,0.,0.])})
            t=load_file(root/'project/adapter_model.safetensors');self.assertTrue(torch.equal(t[prefix+'.lora_B.weight'][0],torch.zeros(2)))
            torch.testing.assert_close(t[other+'.lora_B.weight'],b)
            self.assertLess(projected['fraction_of_adapter_retained'],1)

if __name__=='__main__':unittest.main()
