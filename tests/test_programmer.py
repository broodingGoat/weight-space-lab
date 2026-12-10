import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tool.programmer_api import credential, python_block, request_turn, recover_turn


class ProgrammerTransportTests(unittest.TestCase):
    def test_key_is_parsed_as_data_and_never_executed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'key.env'
            p.write_text('export OPENAI_API_KEY="literal-$(do-not-execute)" # comment\n')
            self.assertEqual(credential(p),'literal-$(do-not-execute)')

    def test_program_requires_exactly_one_valid_block(self):
        self.assertEqual(python_block('Hypothesis.\n```python\nprint(1)\n```'),'print(1)\n')
        for text in ('No program', '```python\nx =\n```', '```python\nx=1\n```\n```python\ny=2\n```'):
            with self.assertRaises((ValueError,SyntaxError)):
                python_block(text)

    def test_transport_saves_program_without_executing_it_or_saving_key(self):
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps({'id':'resp_fake','status':'completed','model':'gpt-6-astra',
                'usage':{'input_tokens':1,'output_tokens':1},'output':[{'type':'message','content':[
                    {'type':'output_text','text':'```python\nraise RuntimeError("never execute in API client")\n```'}]}]}).encode()
        with tempfile.TemporaryDirectory() as tmp, patch('tool.programmer_api.urllib.request.urlopen',return_value=Response()):
            with patch.dict('os.environ',{'OPENAI_API_KEY':'secret-test-key'}):
                from tool.programmer_budget import initialize
                budget = Path(tmp) / 'budget.json'
                initialize(budget, {'model':'gpt-6-astra','max_requests':4,'max_input_tokens':1000000,
                    'max_output_tokens':100000,'max_usd':100,'input_usd_per_million':1,'output_usd_per_million':2})
                result=request_turn(tmp,'Synthetic tuning evidence',budget_file=budget)
            self.assertEqual(result['status'],'completed')
            self.assertFalse(result['weight_edit_executed'])
            for p in Path(tmp).rglob('*'):
                if p.is_file():self.assertNotIn('secret-test-key',p.read_text())
            self.assertTrue((Path(tmp)/'turn-001/program.py').is_file())

    def test_recovery_polls_saved_response_without_another_generation(self):
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps({'id':'resp_saved','status':'completed','model':'gpt-6-astra',
                'output':[{'type':'message','content':[{'type':'output_text','text':'```python\nprint(1)\n```'}]}]}).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'receipt.json').write_text(json.dumps({'status':'network_error_or_timeout','response_id':'resp_saved'}))
            with patch.dict(os.environ,{'OPENAI_API_KEY':'test-secret'}), patch('tool.programmer_api.urllib.request.urlopen',return_value=Response()) as call:
                result=recover_turn(path)
            self.assertEqual(result['status'],'completed')
            self.assertEqual(call.call_args.args[0].get_method(),'GET')
            self.assertTrue((path/'program.py').exists())
            self.assertEqual(list(path.glob('turn-*')),[])


class TrialPreparationTests(unittest.TestCase):
    def test_api_log_container_excluded_but_generation_marker_is_not_hidden(self):
        from tool.evaluation_cli import inventory
        with tempfile.TemporaryDirectory() as tmp:
            logs=Path(tmp)/'programmer-sessions';logs.mkdir()
            (logs/'api-latest.txt').write_text('API transcript location')
            self.assertEqual(inventory(tmp),[])
            (logs/'adapter.json').write_text('{"raw_response":"must be accounted"}')
            self.assertEqual(inventory(tmp)[0]['accounting'],'malformed_request')

    def test_prepare_and_replay_reuse_anchor_responses_without_regeneration(self):
        from tool.programmed_trial import prepare,replay_state
        from tool.programmer_artifact import file_hash
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'runs'/'source';source.mkdir(parents=True)
            adapter=root/'adapter';adapter.mkdir();session=root/'session';session.mkdir()
            (adapter/'adapter_model.safetensors').write_bytes(b'fixture identity only')
            (adapter/'adapter_config.json').write_bytes(b'{}')
            (adapter/'edit-manifest.json').write_text(json.dumps({'weight_sha256':file_hash(adapter/'adapter_model.safetensors'),
                'config_sha256':file_hash(adapter/'adapter_config.json')}))
            (source/'request.json').write_text(json.dumps({'experiment_plan':{},'task':{'title':'fixture'}}))
            rows=[{'candidate_id':name,'cells':[{'run_id':'saved-'+name,'task_id':'coding-01'}],
                   'adapter_path':'saved/'+name,'accepted':False}for name in ('base','final','checkpoint-21','scale-0p5')]
            (source/'experiment.json').write_text(json.dumps({'ledger':rows,'tuning_ids':['coding-01'],'check_ids':['coding-07']}))
            for row in rows:(source/(row['candidate_id']+'-scores.json')).write_text('{"saved":true}')
            directory=prepare(source,adapter,session)
            report=json.loads((directory/'experiment.json').read_text())
            self.assertEqual([r['cells']for r in report['ledger']],[r['cells']for r in rows])
            self.assertEqual(report['best_candidate_id'],'scale-0p5')
            report['ledger'].append({'candidate_id':'programmer-001','cells':[]})
            report['focus_candidate_id']='programmer-001'
            (directory/'experiment.json').write_text(json.dumps(report))
            replay=root/'replay';replay.mkdir();replay_state(directory,replay)
            restored=json.loads((replay/'experiment.json').read_text())
            self.assertEqual(len(restored['ledger']),4)
            self.assertNotIn('focus_candidate_id',restored)

            # A composed follow-up must preserve the additional Astra reference
            # through replay, and must use a distinct candidate identity.
            extra={'candidate_id':'programmer-001','cells':[],'adapter_path':'saved/astra','accepted':False}
            rows.append(extra)
            (source/'programmer-001-scores.json').write_text('{"saved":true}')
            (source/'experiment.json').write_text(json.dumps({'ledger':rows,'tuning_ids':['coding-01'],'check_ids':['coding-07']}))
            adapter_manifest=json.loads((adapter/'edit-manifest.json').read_text())
            adapter_manifest['spec']={'provenance':{'method':'composition'}}
            (adapter/'edit-manifest.json').write_text(json.dumps(adapter_manifest))
            combined=prepare(source,adapter,session,candidate_id='half-plus-astra',extra_reference_ids=['programmer-001'])
            followup=json.loads((combined/'experiment.json').read_text())
            self.assertEqual(len(followup['ledger']),5)
            request=json.loads((combined/'request.json').read_text())
            self.assertEqual(request['experiment_plan']['trial']['candidate_id'],'half-plus-astra')
            self.assertIn('composition',request['experiment_plan']['selection'])
            self.assertIn('no new API call',followup['programmer']['evidence_note'])
            replay2=root/'replay2';replay2.mkdir();replay_state(combined,replay2)
            self.assertEqual(len(json.loads((replay2/'experiment.json').read_text())['ledger']),5)

            rows[3]['weight_sha256']='half-source-hash'
            (source/'experiment.json').write_text(json.dumps({'ledger':rows,'tuning_ids':['coding-01'],'check_ids':['coding-07']}))
            adapter_manifest['spec']={'parent':'scale-0p5'}
            adapter_manifest['parent_weight_sha256']='half-source-hash'
            (adapter/'edit-manifest.json').write_text(json.dumps(adapter_manifest))
            child=prepare(source,adapter,session,candidate_id='programmer-002')
            trial=json.loads((child/'request.json').read_text())['experiment_plan']['trial']
            self.assertEqual(trial['parent_id'],'scale-0p5')
            self.assertEqual(trial['parent_weight_sha256'],'half-source-hash')
            self.assertTrue(trial['edit_manifest_file_sha256'])
            adapter_manifest['parent_weight_sha256']='wrong-source'
            (adapter/'edit-manifest.json').write_text(json.dumps(adapter_manifest))
            with self.assertRaisesRegex(ValueError,'parent hash'):
                prepare(source,adapter,session,candidate_id='bad-parent')


class ArtifactTests(unittest.TestCase):
    def test_edit_of_edited_parent_reuses_its_norms_and_original_denominator(self):
        import torch
        from safetensors.torch import save_file,load_file
        from tool.programmer_artifact import export,file_hash
        from tool.core import digest
        from tool.evaluate import canonical
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'half';source.mkdir();work=root/'work';(work/'edits').mkdir(parents=True)
            modules=['base_model.model.model.layers.0.mlp.down_proj','base_model.model.model.layers.1.mlp.up_proj']
            original=torch.tensor([[2.,0.],[0.,1.]])
            tensors={m+'.lora_A.weight':torch.eye(2) for m in modules}
            tensors.update({m+'.lora_B.weight':original*(.5 if i==0 else 1.)for i,m in enumerate(modules)})
            save_file(tensors,source/'adapter_model.safetensors')
            (source/'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','r':2,'lora_alpha':2}))
            norms={m:float(original.norm())for m in modules}
            parent_norms={m:float(tensors[m+'.lora_B.weight'].norm())for m in modules}
            manifest={'weight_sha256':file_hash(source/'adapter_model.safetensors'),'config_sha256':file_hash(source/'adapter_config.json'),
                      'spec':{'id':'scale-0p5'},'module_update_norms':parent_norms}
            manifest['manifest_sha256']=digest(canonical(manifest))
            (source/'edit-manifest.json').write_text(json.dumps(manifest))
            target=modules[1]+'.lora_B.weight';value=original.clone();value[0,1]=.25
            save_file({'value':value},work/'edits'/(target+'.safetensors'))
            report=export(source,work,root/'candidate',norms,{'model':'gpt-6-astra'},parent_id='scale-0p5')
            self.assertEqual(report['spec']['parent'],'scale-0p5')
            self.assertEqual(report['parent_weight_sha256'],manifest['weight_sha256'])
            self.assertAlmostEqual(report['module_update_norms'][modules[0]],parent_norms[modules[0]])
            self.assertAlmostEqual(report['fraction_of_adapter_retained'],(1.25+5.0625)/10,places=6)
            saved=load_file(root/'candidate/adapter_model.safetensors')
            self.assertTrue(torch.equal(saved[modules[0]+'.lora_B.weight'],tensors[modules[0]+'.lora_B.weight']))
            manifest['module_update_norms'][modules[0]]*=2
            (source/'edit-manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'manifest'):
                export(source,work,root/'bad',norms,{},parent_id='scale-0p5')

    def test_b_only_default_refuses_a_and_explicit_scope_records_it(self):
        import torch
        from safetensors.torch import save_file
        from tool.programmer_artifact import export
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            work = root / 'work'
            (work / 'edits').mkdir(parents=True)
            module = 'base_model.model.model.layers.1.mlp.down_proj'
            a, b = module + '.lora_A.weight', module + '.lora_B.weight'
            tensors = {a: torch.eye(2), b: torch.eye(2)}
            save_file(tensors, source / 'adapter_model.safetensors')
            (source / 'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','r':2,'lora_alpha':2}))
            proposal = tensors[a].clone()
            proposal[0, 1] = 0.25
            save_file({'value': proposal}, work / 'edits' / (a + '.safetensors'))
            with self.assertRaisesRegex(ValueError, 'B-only'):
                export(source, work, root / 'refused', {module: 2**0.5}, {})
            self.assertFalse((root / 'refused').exists())
            result = export(source, work, root / 'explicit', {module: 2**0.5}, {}, write_scope='A+B')
            self.assertEqual(result['write_scope'], 'A+B')

    def test_scalar_and_unknown_tensor_rejected_nonuniform_edit_survives_reload(self):
        import torch
        from safetensors.torch import save_file,load_file
        from tool.programmer_artifact import export,file_hash
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();work=root/'work';(work/'edits').mkdir(parents=True)
            module='base_model.model.model.layers.18.mlp.down_proj'
            a,b=module+'.lora_A.weight',module+'.lora_B.weight'
            tensors={a:torch.tensor([[1.,2.],[3.,4.]]),b:torch.tensor([[1.,2.],[3.,4.]])}
            save_file(tensors,source/'adapter_model.safetensors')
            (source/'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','r':2,'lora_alpha':2}))
            before=file_hash(source/'adapter_model.safetensors');norms={module:float((tensors[b]@tensors[a]).norm())}
            target=work/'edits'/(b+'.safetensors')
            save_file({'value':tensors[b]*.5},target)
            with self.assertRaisesRegex(ValueError,'scalar'):
                export(source,work,root/'bad',norms,{})
            value=tensors[b].clone();value[0,0]+=1
            save_file({'value':value},target)
            report=export(source,work,root/'good',norms,{'model':'gpt-6-astra'})
            saved=load_file(root/'good/adapter_model.safetensors')
            self.assertTrue(torch.equal(saved[a],tensors[a]));self.assertTrue(torch.equal(saved[b],value))
            self.assertEqual(file_hash(source/'adapter_model.safetensors'),before)
            self.assertEqual(report['changed_tensor_count'],1)
            self.assertAlmostEqual(report['fraction_of_adapter_retained'],float((value@tensors[a]).square().sum())/norms[module]**2)


class ReferenceMountTests(unittest.TestCase):
    """Read-only reference adapters: layout check, receipt, and bind-only-two-files command."""
    def _adapter(self, root, name, rows=2):
        import torch
        from safetensors.torch import save_file
        d=root/name;d.mkdir()
        module='base_model.model.model.layers.0.mlp.down_proj'
        save_file({module+'.lora_A.weight':torch.ones(2,2),module+'.lora_B.weight':torch.ones(rows,2)},d/'adapter_model.safetensors')
        (d/'adapter_config.json').write_text(json.dumps({'r':2,'lora_alpha':2}))
        (d/'training-notes.txt').write_text('must not be mounted')
        return d

    def test_matching_reference_is_hashed_and_mismatch_refused(self):
        from tool.programmer_sandbox import check_references, file_hash
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);target=self._adapter(root,'target');good=self._adapter(root,'good');bad=self._adapter(root,'bad',rows=3)
            receipt=check_references(target,{'V7':good})
            self.assertEqual(receipt['V7']['adapter_sha256'],file_hash(good/'adapter_model.safetensors'))
            self.assertEqual(receipt['V7']['path'],str(good.resolve()))
            with self.assertRaisesRegex(ValueError,'layout'):
                check_references(target,{'V2':bad})
            with self.assertRaisesRegex(ValueError,'tag'):
                check_references(target,{'../x':good})
            with self.assertRaisesRegex(ValueError,'edit target'):
                check_references(target,{'self':target})
            with self.assertRaisesRegex(ValueError,'labels'):
                check_references(target,{'V7':good},{'V2':{}})

    def test_command_binds_only_two_reference_files_read_only(self):
        from tool import programmer_sandbox
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);target=self._adapter(root,'target');ref=self._adapter(root,'ref');base=root/'base';base.mkdir()
            labels=root/'labels.json';labels.write_text(json.dumps({'V7':{'overall':'1.38*'}}))
            with patch.object(programmer_sandbox.shutil,'which',return_value='/usr/bin/bwrap'), \
                 patch.object(programmer_sandbox.sys,'prefix',str(root)):
                (root/'pyvenv.cfg').write_text('')
                cmd=programmer_sandbox.command(root/'p.py',root/'work',target,base,{'V7':ref},labels)
            joined=' '.join(cmd)
            for name in ('adapter_model.safetensors','adapter_config.json'):
                i=cmd.index('/model/references/V7/'+name)
                self.assertEqual(cmd[i-2],'--ro-bind');self.assertEqual(cmd[i-1],str(ref/name))
            self.assertNotIn('training-notes.txt',joined)
            self.assertEqual(cmd[cmd.index('/model/reference-labels.json')-2],'--ro-bind')
            writable=[cmd[i+2] for i,x in enumerate(cmd) if x=='--bind']
            self.assertEqual(writable,['/work'])


@unittest.skipUnless(os.environ.get('LAB_SANDBOX_INTEGRATION')=='1','Real namespace execution requires explicit integration opt-in')
class ProgrammerContainmentTests(unittest.TestCase):
    def test_real_tensor_access_with_network_process_secret_and_write_denial(self):
        import torch
        from safetensors.torch import save_file
        from tool.programmer_sandbox import run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);adapter=root/'adapter';base=root/'base';adapter.mkdir();base.mkdir()
            module='base_model.model.model.layers.0.mlp.down_proj'
            save_file({module+'.lora_A.weight':torch.eye(2),module+'.lora_B.weight':torch.eye(2)},adapter/'adapter_model.safetensors')
            (adapter/'adapter_config.json').write_text(json.dumps({'r':2,'lora_alpha':2}))
            save_file({'model.layers.0.mlp.down_proj.weight':torch.eye(2).to(torch.bfloat16)},base/'model.safetensors')
            program=root/'program.py'
            program.write_text('''import os,socket,json,subprocess
checks=[]
for action in (lambda: socket.socket(),lambda: os.fork(),lambda: subprocess.run(['/usr/bin/true']),lambda: open('/model/adapter/adapter_config.json','w'),lambda: open('/home/test-user/.config/private-provider.env')):
    try:
        action();checks.append(False)
    except (OSError,PermissionError):checks.append(True)
assert all(checks)
assert 'OPENAI_API_KEY' not in os.environ
assert not torch.cuda.is_available()
assert torch.equal(load_base('base_model.model.model.layers.0.mlp.down_proj'),torch.eye(2))
assert torch.equal(load_effective('base_model.model.model.layers.0.mlp.down_proj'),2*torch.eye(2))
print(json.dumps(checks))
''')
            with patch.dict(os.environ,{'OPENAI_API_KEY':'must-not-enter-guest'}):
                result=run(program,root/'work',adapter,base)
            self.assertEqual(result['status'],'completed',result)
            self.assertNotIn('must-not-enter-guest',result['stdout']+result['stderr'])

    def test_reference_adapter_is_readable_labelled_and_not_writable(self):
        import torch
        from safetensors.torch import save_file
        from tool.programmer_sandbox import run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'base';base.mkdir()
            module='base_model.model.model.layers.0.mlp.down_proj'
            for name,scale in (('adapter',1.),('ref',3.)):
                d=root/name;d.mkdir()
                save_file({module+'.lora_A.weight':scale*torch.eye(2),module+'.lora_B.weight':torch.eye(2)},d/'adapter_model.safetensors')
                (d/'adapter_config.json').write_text(json.dumps({'r':2,'lora_alpha':2}))
            save_file({'model.layers.0.mlp.down_proj.weight':torch.eye(2).to(torch.bfloat16)},base/'model.safetensors')
            labels=root/'labels.json';labels.write_text(json.dumps({'V7':{'verdict':'below V1'}}))
            program=root/'program.py'
            program.write_text('''import json
m='base_model.model.model.layers.0.mlp.down_proj'
assert REFERENCES=={'V7':{'verdict':'below V1'}}
assert torch.equal(load_reference('V7',m+'.lora_A.weight'),3*torch.eye(2))
assert torch.equal(load_reference_delta('V7',m),3*torch.eye(2))
assert torch.equal(load(m+'.lora_A.weight'),torch.eye(2))
denied=[]
for action in (lambda: open('/model/references/V7/adapter_config.json','w'),lambda: save_edit('V7/'+m+'.lora_B.weight',torch.eye(2))):
    try:
        action();denied.append(False)
    except (OSError,ValueError,KeyError):denied.append(True)
assert all(denied) and edited()==[]
print('REFERENCE_OK')
''')
            result=run(program,root/'work',root/'adapter',base,{'V7':root/'ref'},labels)
            self.assertEqual(result['status'],'completed',result)
            self.assertIn('REFERENCE_OK',result['stdout'])
            self.assertIn('V7',result['references']);self.assertTrue(result['references_mounted_read_only'])


if __name__=='__main__':unittest.main()
