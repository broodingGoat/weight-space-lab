import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from tool.extraction import extract, extraction_identity
from tool.evaluate import authorize, score, test_identity, validate_oracle
from tool.value_codec import encode
from tool.sandbox import Sandbox, SandboxUnavailable
from tool.evaluation_cli import inventory, run


class ExtractionTests(unittest.TestCase):
    def test_strict_lenient_and_ambiguous_outputs(self):
        body='def add(a,b): return a+b'
        strict=extract('```python\n'+body+'\n```','add')
        self.assertTrue(strict['strict']);self.assertTrue(strict['lenient'])
        for text in (body,'Here is code:\n```python\n'+body+'\n```'):
            result=extract(text,'add');self.assertFalse(result['strict']);self.assertTrue(result['lenient'])
        for text in ('Implementation task: add two numbers', '```python\n'+body+'\n```\n```python\nx=1\n```',
                     '```javascript\n'+body+'\n```','def other(): return 1',body+'\nadd(1,2)'):
            self.assertFalse(extract(text,'add')['lenient'],text)
        self.assertEqual(len(extraction_identity()['sha256']),64)

    def test_codec_preserves_types_and_ignores_dictionary_order(self):
        self.assertNotEqual(encode({1:['x']}),encode({'1':['x']}))
        self.assertNotEqual(encode(True),encode(1))
        self.assertNotEqual(encode((1,2)),encode([1,2]))
        self.assertEqual(encode({'a':1,'b':2}),encode({'b':2,'a':1}))
        with self.assertRaises(ValueError):encode(float('nan'))


class AccessTests(unittest.TestCase):
    def test_holdout_refused_and_explicit_override_logged_before_execution(self):
        task={'id':'synthetic-holdout','split':'holdout','function':'add','tests':[{'args':[1,2],'expected':3}]}
        with self.assertRaises(PermissionError):authorize(task)
        with self.assertRaises(PermissionError):authorize(task,allow_holdout=True)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'access.jsonl';authorize(task,allow_holdout=True,access_log=path,reason='synthetic access fixture')
            record=json.loads(path.read_text());self.assertEqual(record['test_sha256'],test_identity(task))
            self.assertEqual(record['reason'],'synthetic access fixture')
        task['split']='selection'
        with self.assertRaises(PermissionError):authorize(task,allow_holdout=True)

    def test_oracle_hash_mismatch_refused(self):
        task={'id':'dev','split':'development','function':'add','tests':[{'args':[1,2],'expected':3}]}
        with self.assertRaises(ValueError):score('def add(a,b): return a+b',task,None,{'valid':True,'test_sha256':'wrong'})

    def test_inventory_accounts_for_outputs_case_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/'one';d.mkdir()
            (d/'request.json').write_text(json.dumps({'task':{'title':'test'},'reuse_from':{'base':'prior'}}))
            (d/'adapter.json').write_text(json.dumps({'raw_response':'hello','generation_profile_verified':True}))
            (d/'ablation.json').write_text(json.dumps({'cases':[{'id':'full','raw_response':'hello'}]}))
            rows=inventory(tmp)
            self.assertEqual(len(rows),3)
            self.assertEqual(rows[0]['accounting'],'historical_reference')
            self.assertTrue(rows[1]['generation_profile_verified'])

    def test_unverified_backend_never_executes(self):
        self.assertEqual(Sandbox().run('raise RuntimeError()', 'probe')['status'],'infrastructure_error')


# Explicit opt-in for real namespace tests: a restricted agent sandbox may not
# permit creating the namespaces. The acceptance run must have no skips here.
@unittest.skipUnless(os.environ.get('LAB_SANDBOX_INTEGRATION')=='1','Enable real isolation with LAB_SANDBOX_INTEGRATION=1')
class SandboxIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sandbox=Sandbox();cls.sandbox.check()
        cls.task={'id':'fixture','split':'development','function':'add',
                  'tests':[{'args':[2,3],'expected':5},{'args':[-1,1],'expected':0}],
                  'reference':'def add(a,b): return a+b','known_bad':['def add(a,b): return 0']}

    def test_correct_wrong_and_strict_lenient_scores(self):
        validation=validate_oracle(self.task,self.sandbox);self.assertTrue(validation['valid'])
        strict=score('```python\ndef add(a,b): return a+b\n```',self.task,self.sandbox,validation)
        bare=score('def add(a,b): return a+b',self.task,self.sandbox,validation)
        bad=score('```python\ndef add(a,b): return 0\n```',self.task,self.sandbox,validation)
        self.assertTrue(strict['strict_pass']);self.assertTrue(bare['lenient_pass']);self.assertFalse(bare['strict_pass'])
        self.assertFalse(bad['lenient_pass']);self.assertEqual(bad['cases'][0]['verdict'],'wrong_return')

    def test_reference_and_known_bad_validation(self):
        broken=copy.deepcopy(self.task);broken['reference']='def add(a,b): return 0'
        self.assertFalse(validate_oracle(broken,self.sandbox)['valid'])
        broken=copy.deepcopy(self.task);broken['known_bad']=[broken['reference']]
        self.assertFalse(validate_oracle(broken,self.sandbox)['valid'])

    def test_mutation_exception_and_missing_function(self):
        task={'id':'mut','split':'development','function':'f','no_mutation':True,
              'tests':[{'args':[[1,1]],'expected':[1]}],
              'reference':'def f(x): return list(dict.fromkeys(x))',
              'known_bad':['def f(x):\n x[:]=list(dict.fromkeys(x))\n return x']}
        validation=validate_oracle(task,self.sandbox);self.assertTrue(validation['valid'])
        result=score(task['known_bad'][0],task,self.sandbox,validation)
        self.assertEqual(result['cases'][0]['verdict'],'input_mutation')
        missing=score('def g(): return 0',task,self.sandbox,validation)
        self.assertFalse(missing['lenient_pass']);self.assertEqual(missing['cases'],[])
        result=self.sandbox.run('def f(): raise ValueError()', 'f')
        self.assertEqual(result['exception'],'ValueError')

    def test_host_files_network_child_process_and_root_are_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker=Path(tmp)/'secret';marker.write_text('host-only synthetic marker')
            code=f'''def f():
 import os,socket,subprocess
 outcomes=[]
 for action in (lambda: open({str(marker)!r}).read(),lambda: socket.socket(),lambda: os.fork(),lambda: subprocess.run(['/usr/bin/true']),lambda: open('/usr/new-file','w'),lambda: os.unshare(0x10000000),lambda: open('/dev/shm/new-file','w')):
  try:
   action();outcomes.append(False)
  except (OSError,AttributeError): outcomes.append(True)
 return outcomes
'''
            result=self.sandbox.run(code,'f')
            self.assertEqual(result['value'],encode([True]*7))
            self.assertEqual(marker.read_text(),'host-only synthetic marker')

    def test_cpu_wall_memory_and_direct_output_limits(self):
        spin=self.sandbox.run('def f():\n while True: pass','f')
        self.assertIn(spin['status'],('timeout','runtime_error','cpu_limit'))
        sleep=self.sandbox.run('def f():\n import time\n time.sleep(10)','f')
        self.assertEqual(sleep['status'],'timeout')
        memory=self.sandbox.run('def f(): return bytearray(1024**3)','f')
        self.assertEqual(memory.get('exception'),'MemoryError')
        flood=self.sandbox.run('def f():\n import os\n while True: os.write(1,b"x"*4096)','f')
        self.assertEqual(flood['status'],'output_limit')
        file_limit=self.sandbox.run('def f():\n import os\n try:\n  with open("/tmp/big", "wb") as s: s.write(b"x"*(2*1024**2))\n except OSError: pass\n return os.path.getsize("/tmp/big")','f')
        self.assertEqual(file_limit['value'],encode(1024**2))
        # Backend still works after kills; fork/exec are denied rather than
        # trusting timeout to eventually reap an uncontrolled child tree.
        self.assertEqual(self.sandbox.run('def f(): return 7','f')['value'],encode(7))

    def test_saved_inventory_dedup_hashes_and_default_holdout_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);runs=root/'runs';runs.mkdir();task={'title':'fixture'}
            from tool.core import digest
            from tool.evaluate import canonical
            dev=copy.deepcopy(self.task);hold=copy.deepcopy(self.task);hold.update(id='hold',split='holdout')
            manifest={'tasks':[dev,hold],'bindings':[{'prompt_task_sha256':digest(canonical(task)),'task_id':'fixture'}]}
            path=root/'manifest.json';path.write_text(json.dumps(manifest))
            for run_id in ('one','two'):
                d=runs/run_id;d.mkdir();(d/'request.json').write_text(json.dumps({'task':task}))
                (d/'base.json').write_text(json.dumps({'raw_response':'```python\ndef add(a,b): return a+b\n```','generation_profile_verified':True}))
            result=run(runs,path,root/'report.json',sandbox=self.sandbox)
            self.assertTrue(result['new_generation_gate_passed'])
            self.assertEqual(len(result['scores']),1);self.assertEqual(result['accounting_counts']['duplicate'],1)
            self.assertEqual(result['validations']['hold']['refused_split'],'holdout')
            archived=root/('report-'+result['report_sha256']+'.json')
            self.assertTrue(archived.is_file())
            self.assertEqual(json.loads(archived.read_text()),result)
            protected=root/'original.json';protected.write_text('{"original":true}')
            with self.assertRaisesRegex(ValueError,'overwrite'):
                run(runs,path,protected,sandbox=self.sandbox)
            self.assertEqual(protected.read_text(),'{"original":true}')
            for score_row in result['scores'].values():
                self.assertEqual(len(score_row['test_sha256']),64)
                self.assertEqual(len(score_row['extraction']['sha256']),64)
