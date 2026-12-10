import json
import tempfile
import unittest
from pathlib import Path

from tool.core import atomic_json
from tool.edit_loop import apply_edit
from tool.compose_edit import compose
from tool.programmer_artifact import file_hash


class ComposeTests(unittest.TestCase):
    def fixture(self,root):
        import torch
        from safetensors.torch import save_file
        torch.set_num_threads(1)
        source=root/'original';source.mkdir()
        modules=['base_model.model.model.layers.18.mlp.down_proj',
                 'base_model.model.model.layers.18.self_attn.q_proj',
                 'base_model.model.model.layers.6.mlp.down_proj']
        a=torch.eye(2);b=torch.tensor([[1.,2.],[3.,4.]])
        weights={};norms={}
        for module in modules:
            weights[module+'.lora_A.weight']=a.clone();weights[module+'.lora_B.weight']=b.clone()
            norms[module]=float((b@a).norm())
        save_file(weights,source/'adapter_model.safetensors')
        atomic_json(source/'adapter_config.json',{'peft_type':'LORA','r':2,'lora_alpha':2})
        half=root/'half';directional=root/'directional'
        apply_edit(source,half,{'operator':'scale_lora_B','layers':[18],'projections':['down_proj','q_proj'],'multiplier':.5},norms,norms)
        apply_edit(source,directional,{'operator':'project_lora_B','layers':[6,18],'projections':['down_proj']},norms,norms,
                   {layer:torch.tensor([1.,0.])for layer in (6,18)})
        return source,half,directional,norms,modules

    def test_composition_preserves_direction_and_applies_scaling_once(self):
        import torch
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);original,half,directional,norms,modules=self.fixture(root)
            before=[file_hash(p/'adapter_model.safetensors')for p in (original,half,directional)]
            result=compose(original,half,directional,root/'combined',norms)
            source=load_file(original/'adapter_model.safetensors');parent=load_file(directional/'adapter_model.safetensors')
            saved=load_file(root/'combined/adapter_model.safetensors')
            for index,module in enumerate(modules):
                self.assertTrue(torch.equal(saved[module+'.lora_A.weight'],source[module+'.lora_A.weight']))
                self.assertTrue(torch.equal(saved[module+'.lora_B.weight'],parent[module+'.lora_B.weight']*(.5 if index<2 else 1)))
            expected=sum(float((saved[m+'.lora_B.weight']@saved[m+'.lora_A.weight']).square().sum())for m in modules)/sum(n*n for n in norms.values())
            self.assertAlmostEqual(result['fraction_of_adapter_retained'],expected)
            self.assertEqual(result['changed_tensor_count_from_original'],3)
            self.assertTrue(result['component_sources_unchanged'])
            self.assertEqual(result['parent_weight_sha256'],before[2])
            self.assertEqual(result['source_weight_sha256'],before[0])
            self.assertEqual(before,[file_hash(p/'adapter_model.safetensors')for p in (original,half,directional)])

    def test_mismatched_parent_or_tampered_component_refused(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);original,half,directional,norms,_=self.fixture(root)
            path=directional/'edit-manifest.json';m=json.loads(path.read_text());m['parent_weight_sha256']='wrong';atomic_json(path,m)
            with self.assertRaisesRegex(ValueError,'same original parent'):
                compose(original,half,directional,root/'bad',norms)
            self.assertFalse((root/'bad').exists())


if __name__=='__main__':unittest.main()
