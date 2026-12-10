import copy
import json
import tempfile
import unittest
from pathlib import Path

from tool import evaluate
from tool.core import atomic_json, digest
from tool.evaluate import canonical, test_identity
from tool.evaluation_cli import inventory
from tool.extraction import extraction_identity
from tool.generation_gate import verify


class GenerationGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.runs=Path(self.tmp.name)/'runs';self.runs.mkdir()
        self.manifest=Path(self.tmp.name)/'manifest.json'
        self.task={'id':'dev','split':'development','function':'f','tests':[{'args':[],'expected':1}]}
        atomic_json(self.manifest,{'tasks':[self.task]})
        self.directory=self.runs/('a'*32);self.directory.mkdir()
        atomic_json(self.directory/'request.json',{'task':{'title':'test'}})
        atomic_json(self.directory/'base.json',{'raw_response':'def f(): return 1'})
        entries=inventory(self.runs)
        for entry in entries:
            entry.pop('raw_response',None)
            entry.update(accounting='scored',request_sha256=digest((self.directory/'request.json').read_bytes()),
                         artifact_sha256=digest((self.directory/'base.json').read_bytes()))
        self.report={'protocol':evaluate.VERSION,'status':'complete','new_generation_gate_passed':True,'generation_performed':False,
                     'manifest_sha256':digest(self.manifest.read_bytes()),'extraction':extraction_identity(),
                     'validations':{'dev':{'valid':True,'test_sha256':test_identity(self.task)}},
                     'scores':{'score':{'scorer_sha256':digest(Path(evaluate.__file__).read_bytes())}},'entries':entries}
        self.save_report()

    def save_report(self):
        report=copy.deepcopy(self.report);report['report_sha256']=digest(canonical(report))
        atomic_json(self.runs/'offline-evaluation.json',report)

    def test_current_inventory_passes_and_added_output_blocks(self):
        self.assertTrue(verify(self.runs,self.manifest)['verified'])
        atomic_json(self.directory/'inherited.json',{'raw_response':'echo'})
        with self.assertRaisesRegex(ValueError,'responses changed'):verify(self.runs,self.manifest)

    def test_pending_job_excludes_only_its_own_outputs_and_aliases(self):
        pending=self.runs/('b'*32);pending.mkdir()
        atomic_json(pending/'request.json',{'task':{},'reuse_from':{'base':'a'*32}})
        self.assertTrue(verify(self.runs,self.manifest,pending_run=pending.name)['verified'])
        atomic_json(self.directory/'adapter.json',{'raw_response':'new'})
        with self.assertRaisesRegex(ValueError,'responses changed'):
            verify(self.runs,self.manifest,pending_run=pending.name)

    def test_modified_output_or_request_blocks(self):
        for name in ('base.json','request.json'):
            path=self.directory/name;before=path.read_bytes();path.write_bytes(before+b' ')
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'responses changed'):verify(self.runs,self.manifest)
            path.write_bytes(before)

    def test_report_integrity_and_stale_oracles_block(self):
        path=self.runs/'offline-evaluation.json'
        row=json.loads(path.read_text());row['status']='blocked';atomic_json(path,row)
        with self.assertRaisesRegex(ValueError,'hash is invalid'):verify(self.runs,self.manifest)
        self.report['validations']={};self.save_report()
        with self.assertRaisesRegex(ValueError,'oracle validation'):verify(self.runs,self.manifest)

    def test_changed_manifest_or_scorer_blocks(self):
        before=self.manifest.read_bytes();self.manifest.write_bytes(before+b' ')
        with self.assertRaisesRegex(ValueError,'tests or extraction changed'):verify(self.runs,self.manifest)
        self.manifest.write_bytes(before);self.report['scores']['score']['scorer_sha256']='wrong';self.save_report()
        with self.assertRaisesRegex(ValueError,'Scorer changed'):verify(self.runs,self.manifest)


if __name__=='__main__':unittest.main()
