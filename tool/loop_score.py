"""CPU-only scorer subprocess for one candidate; model code executes only in sandbox."""
import argparse,json
from pathlib import Path
from .core import atomic_json
from .evaluate import score,validate_oracle
from .sandbox import Sandbox


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--request',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    request=json.loads(args.request.read_text());manifest=json.loads(Path(request['manifest']).read_text())
    tasks={t['id']:t for t in manifest['tasks'] if t['split']=='development'}
    backend=Sandbox();backend.check();results=[]
    for cell in request['cells']:
        task=tasks[cell['task_id']]
        validation=validate_oracle(task,backend)
        if not validation['valid']:raise ValueError('Invalid task oracle')
        response=json.loads(Path(cell['response_path']).read_text())
        result=score(response['raw_response'],task,backend,validation)
        if result['status']!='scored':raise RuntimeError('Scoring infrastructure failure')
        results.append({'task_id':task['id'],'run_id':cell['run_id'],'role':cell['role'],'score':result})
    atomic_json(args.output,{'cells':results,'sandbox':backend.identity})


if __name__=='__main__':main()
