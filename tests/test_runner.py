"""Real supervisor/worker subprocess checks with a tiny fixture worker, no GPU."""
import json
import os
import shutil
import signal
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tool import runner
from tool.core import atomic_json, ConflictError


class DurableRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copytree(runner.ROOT / 'tool', self.root / 'tool', ignore=shutil.ignore_patterns('__pycache__', 'web'))
        (self.root / 'tool/worker.py').write_text('''import argparse,json,time
from pathlib import Path
from .core import atomic_json
p=argparse.ArgumentParser()
for name in ('request','role','output','progress'):p.add_argument('--'+name)
a=p.parse_args(); d=Path(a.output).parent
if (d/'slow').exists():time.sleep(30)
if (d/('fail.'+a.role)).exists():raise SystemExit(7)
atomic_json(Path(a.output),{'raw_response':a.role,'source':{'files':{}}})
''')
        self.root_patch = patch.object(runner, 'ROOT', self.root)
        self.root_patch.start(); self.addCleanup(self.root_patch.stop)
        self.gate_patch = patch('tool.generation_gate.verify', return_value={'verified': True, 'fixture': True})
        self.gate_patch.start(); self.addCleanup(self.gate_patch.stop)
        self.runs = self.root / 'runs'; self.runs.mkdir()
        self.jobs = []
        self.addCleanup(self.stop_jobs)

    def job(self, name='a'):
        d=self.runs/(name*32);d.mkdir();self.jobs.append(d)
        atomic_json(d/'request.json',{'config':{},'task':{'title':'fixture'},'execution_roles':['base','inherited']})
        atomic_json(d/'run.json',{'id':d.name,'status':'running','title':'fixture','created_at':time.time()})
        return d

    def wait(self, d, predicate=lambda r:r['status']!='running'):
        limit=time.monotonic()+10
        while time.monotonic()<limit:
            row=runner.status(d)
            if predicate(row):return row
            time.sleep(.05)
        self.fail('job did not reach expected state: '+str(row))

    def stop_jobs(self):
        for d in self.jobs:
            row=json.loads((d/'run.json').read_text())
            for key in ('worker','owner'):
                if runner.alive(row.get(key)):
                    try:os.killpg(row[key]['pid'],signal.SIGKILL)
                    except ProcessLookupError:pass
        time.sleep(.15)

    def test_complete_persisted_and_readable_by_second_client(self):
        d=self.job();runner.launch(d)
        row=self.wait(d)
        self.assertEqual(row['status'],'complete',row)
        self.assertTrue((d/'base.receipt.json').exists())
        self.assertTrue((d/'inherited.receipt.json').exists())
        self.assertIsNone(runner.active_id(self.runs))
        with self.assertRaisesRegex(ValueError,'Only failed'):
            runner.launch(d,resume=True)

    def test_replay_uses_saved_config_and_task_in_new_job(self):
        original=self.job();runner.launch(original)
        self.assertEqual(self.wait(original)['status'],'complete')
        run_id=runner.replay(original);replayed=self.runs/run_id;self.jobs.append(replayed)
        row=self.wait(replayed)
        self.assertEqual(row['status'],'complete',row)
        self.assertEqual(row['replayed_from'],original.name)
        self.assertEqual(json.loads((original/'request.json').read_text()),json.loads((replayed/'request.json').read_text()))

    def test_failed_role_resume_reuses_completed_role(self):
        d=self.job();(d/'fail.inherited').touch();runner.launch(d)
        self.assertEqual(self.wait(d)['status'],'failed')
        before=(d/'base.json').stat().st_mtime_ns
        (d/'fail.inherited').unlink()
        with patch.object(runner,'source_unchanged') as source_check:
            runner.launch(d,resume=True)
            source_check.assert_called_once()
        row=self.wait(d)
        self.assertEqual(row['status'],'complete',row)
        self.assertEqual((d/'base.json').stat().st_mtime_ns,before)
        self.assertEqual(row['attempts'][0]['status'],'failed')

    def test_cancel_and_cross_client_lock(self):
        d=self.job();(d/'slow').touch();runner.launch(d)
        self.wait(d,lambda r:bool(r.get('worker')))
        self.assertEqual(runner.active_id(self.runs),d.name)
        other=self.job('b')
        with self.assertRaises(ConflictError):runner.launch(other)
        runner.cancel(d)
        self.assertEqual(self.wait(d)['status'],'cancelled')
        self.assertFalse((d/'base.receipt.json').exists())

    def test_resume_refuses_modified_output_request_and_engine(self):
        d=self.job();(d/'fail.inherited').touch();runner.launch(d);self.wait(d)
        original=(d/'base.json').read_bytes();(d/'base.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'output changed'):runner.launch(d,resume=True)
        (d/'base.json').write_bytes(original)
        with patch.object(runner,'engine_identity',return_value={}):
            with self.assertRaisesRegex(ValueError,'runtime changed'):runner.launch(d,resume=True)
        (d/'request.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'runtime changed'):runner.launch(d,resume=True)

    def test_supervisor_death_keeps_gpu_locked_until_worker_exits(self):
        d=self.job();(d/'slow').touch();runner.launch(d)
        row=self.wait(d,lambda r:bool(r.get('worker')))
        os.killpg(row['owner']['pid'],signal.SIGKILL)
        time.sleep(.15)
        self.assertEqual(runner.status(d)['status'],'interrupted')
        with self.assertRaises(ConflictError):runner.launch(self.job('b'))
        runner.cancel(d)
        deadline=time.monotonic()+5
        while runner.active_directory() is not None and time.monotonic()<deadline:time.sleep(.05)
        self.assertIsNone(runner.active_directory())


if __name__=='__main__':unittest.main()
