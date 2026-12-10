"""Actual loopback HTTP checks; opt in alongside namespace integration tests."""
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from tool.core import atomic_json
from tool.server import Lab, handler


@unittest.skipUnless(os.environ.get('LAB_SANDBOX_INTEGRATION')=='1','Enable actual loopback with LAB_SANDBOX_INTEGRATION=1')
class BrowserJobAPITests(unittest.TestCase):
    def test_validation_and_resume_use_authenticated_shared_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=root/'config.toml';config.write_text(Path('config.example.toml').read_text())
            task=root/'task.json';atomic_json(task,{'title':'test','implementation_task':'Write f','constraints':[]})
            lab=Lab(config,task)
            server=ThreadingHTTPServer(('127.0.0.1',0),handler(lab))
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            url=f'http://127.0.0.1:{server.server_port}'
            def post(path,token,body):
                req=urllib.request.Request(url+path,data=json.dumps(body).encode(),headers={'X-Lab-Token':token,'Content-Type':'application/json'})
                return json.loads(urllib.request.urlopen(req,timeout=5).read())
            try:
                with self.assertRaises(urllib.error.HTTPError) as rejected:
                    post('/api/resume','wrong',{'id':'a'*32})
                self.assertEqual(rejected.exception.code,403)
                with patch.object(lab,'resume',return_value='a'*32) as resume:
                    self.assertEqual(post('/api/resume',lab.token,{'id':'a'*32})['id'],'a'*32)
                    resume.assert_called_once_with('a'*32)
                with patch.object(lab,'revalidate',return_value={'generation_gate':{'verified':True}}) as validate:
                    self.assertTrue(post('/api/validation/recheck',lab.token,{})['generation_gate']['verified'])
                    validate.assert_called_once()
                with patch.object(lab, 'experiment_task', return_value={'variants': []}) as inspect:
                    self.assertEqual(post('/api/experiment/task', lab.token,
                        {'experiment_id': 'a'*32, 'candidate_id': 'half', 'task_id': 'coding-01'})['variants'], [])
                    inspect.assert_called_once_with('a'*32, 'half', 'coding-01')
                spec = {'capture_layers': [18], 'last_tokens': 2}
                with patch.object(lab, 'preview_candidate_trace', return_value={'plan_token': 'preview'}) as preview:
                    result = post('/api/candidate-trace/preview', lab.token,
                        {'experiment_id': 'a'*32, 'candidate_id': 'half', 'task_id': 'coding-01', 'specification': spec})
                    self.assertEqual(result['plan_token'], 'preview')
                    preview.assert_called_once_with('a'*32, 'half', 'coding-01', spec)
                with patch.object(lab, 'start_candidate_trace', return_value='b'*32) as start:
                    result = post('/api/candidate-trace/start', lab.token,
                        {'experiment_id': 'a'*32, 'candidate_id': 'half', 'task_id': 'coding-01', 'specification': spec, 'plan_token': 'preview'})
                    self.assertEqual(result['id'], 'b'*32)
                    start.assert_called_once_with('a'*32, 'half', 'coding-01', spec, 'preview')
                req=urllib.request.Request(url+'/api/validation',headers={'X-Lab-Token':lab.token})
                result=json.loads(urllib.request.urlopen(req,timeout=5).read())
                self.assertFalse(result['generation_gate']['verified'])
                self.assertIsNone(result['saved_evidence'])
                html=urllib.request.urlopen(url,timeout=5).read().decode()
                self.assertIn('Evidence validation',html)
                self.assertIn(lab.token,html)
                self.assertNotIn('__LAB_TOKEN__',html)
            finally:
                server.shutdown();server.server_close();thread.join(timeout=5)


if __name__=='__main__':unittest.main()
