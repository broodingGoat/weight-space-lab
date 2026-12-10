"""Generic export uses tiny synthetic LoRA factors, never real model checkpoints."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tool.programmer_artifact import export, file_hash


class ParentExportTests(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file
        self.torch = torch
        self.save_file = save_file
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.parent = self.root / 'v1'
        self.parent.mkdir()
        self.modules = ['base_model.model.model.layers.0.mlp.down_proj', 'base_model.model.model.layers.1.mlp.up_proj']
        self.weights = {module + '.lora_A.weight': torch.eye(2) for module in self.modules}
        self.weights.update({self.modules[0] + '.lora_B.weight': torch.tensor([[2.,0.],[0.,1.]]),
                             self.modules[1] + '.lora_B.weight': torch.tensor([[1.,1.],[0.,2.]])})
        save_file(self.weights, self.parent / 'adapter_model.safetensors')
        (self.parent / 'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','r':2,'lora_alpha':2}))
        self.work = self.root / 'work'
        self.propose(self.work, self.modules[0], self.weights[self.modules[0] + '.lora_B.weight'] + torch.tensor([[0.,.25],[0.,0.]]))

    def propose(self, work, module, value):
        (work / 'edits').mkdir(parents=True)
        self.save_file({'value':value}, work / 'edits' / (module + '.lora_B.weight.safetensors'))

    def test_fresh_v1_has_own_norms_and_verified_lineage_without_old_experiment(self):
        before = file_hash(self.parent / 'adapter_model.safetensors')
        result = export(self.parent, self.work, self.root / 'candidate', provenance={'fixture':True}, parent_id='v1')
        self.assertEqual(result['spec']['parent'], 'v1')
        self.assertEqual(result['retention_reference']['kind'], 'parent_adapter')
        self.assertEqual(result['retention_reference']['weight_sha256'], before)
        self.assertEqual(result['parent_weight_sha256'], before)
        self.assertAlmostEqual(result['retention_reference']['squared_update_norm'], 11.)
        self.assertAlmostEqual(result['fraction_of_adapter_retained'], 11.0625/11.)
        self.assertEqual(file_hash(self.parent / 'adapter_model.safetensors'), before)
        self.assertEqual(result['write_scope'], 'B')

    def test_parent_norms_include_alpha_over_rank_scaling(self):
        from tool.programmer_artifact import module_norms
        config = {'peft_type':'LORA','r':2,'lora_alpha':3}
        norms = module_norms(self.weights, config)
        for module in self.modules:
            expected = ((3/2) * (self.weights[module + '.lora_B.weight'] @ self.weights[module + '.lora_A.weight'])).norm()
            self.assertAlmostEqual(norms[module], float(expected), places=5)

    def test_edit_chain_can_keep_v1_as_fixed_retention_reference(self):
        candidate = self.root / 'candidate'
        export(self.parent, self.work, candidate, parent_id='v1')
        work2 = self.root / 'work2'
        self.propose(work2, self.modules[1], self.weights[self.modules[1] + '.lora_B.weight'] + self.torch.tensor([[0.,0.],[.25,0.]]))
        result = export(candidate, work2, self.root / 'child', parent_id='candidate', reference_adapter=self.parent)
        self.assertEqual(result['parent_weight_sha256'], file_hash(candidate / 'adapter_model.safetensors'))
        self.assertEqual(result['retention_reference']['weight_sha256'], file_hash(self.parent / 'adapter_model.safetensors'))
        self.assertEqual(result['retention_reference']['kind'], 'reference_adapter')
        self.assertAlmostEqual(result['fraction_of_adapter_retained'], 11.125/11.)
        self.assertTrue(result['source_unchanged'])
        self.assertTrue(result['unselected_tensors_unchanged'])

    def test_zero_energy_reference_is_explicitly_unmeasured(self):
        for name in self.weights:
            if name.endswith('.lora_B.weight'):
                self.weights[name].zero_()
        self.save_file(self.weights, self.parent / 'adapter_model.safetensors')
        result = export(self.parent, self.work, self.root / 'candidate', parent_id='v1')
        self.assertIsNone(result['fraction_of_adapter_retained'])
        self.assertIn('zero update energy', result['retention_unmeasured_reason'])

    def test_present_parent_manifest_is_still_validated(self):
        candidate = self.root / 'candidate'
        export(self.parent, self.work, candidate, parent_id='v1')
        path = candidate / 'edit-manifest.json'
        manifest = json.loads(path.read_text())
        manifest['module_update_norms'][self.modules[0]] *= 2
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'manifest'):
            export(candidate, self.work, self.root / 'refused', parent_id='candidate')
        self.assertFalse((self.root / 'refused').exists())

    def test_cli_does_not_require_a_reference_experiment(self):
        provenance = self.root / 'provenance.json'
        provenance.write_text('{"fixture":true}')
        completed = subprocess.run([sys.executable, '-B', '-m', 'tool.programmer_artifact',
            '--source', str(self.parent), '--work', str(self.work), '--destination', str(self.root / 'cli-candidate'),
            '--parent-id', 'v1', '--provenance', str(provenance)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)['retention_reference']['kind'], 'parent_adapter')
