"""Prepare or launch the fixed first persistent-edit experiment."""
import argparse
import json
import time
import uuid
from pathlib import Path

from .core import atomic_json,digest,load_config,read_task,resolve_path
from .evaluate import canonical


def development_tasks(manifest):
    selected=[t for t in manifest['tasks'] if t.get('split')=='development' and t['id'].startswith('coding-')]
    if len(selected)!=12:raise ValueError('Expected exactly the 12 fixed development tasks')
    return [{'id':t['id'],'task':{'title':t['id']+' · '+t['function'],'implementation_task':t['prompt'],'constraints':[]}} for t in selected]


def prepare(config_path,edited_path,manifest_path,task_path):
    config=load_config(config_path);runs=resolve_path(config_path,config['output']['runs_dir'])
    manifest=json.loads(manifest_path.read_text());tasks=development_tasks(manifest)
    before_tests=digest(canonical(manifest['tasks']))
    for task in tasks:
        task_hash=digest(canonical(task['task']))
        matching=[b for b in manifest['bindings'] if b['prompt_task_sha256']==task_hash]
        if matching and matching[0]['task_id']!=task['id']:raise ValueError('Prompt binding collision')
        if not matching:manifest['bindings'].append({'prompt_task_sha256':task_hash,'task_id':task['id'],
            'rationale':'Frozen development prompt, canonical task wrapper, shared across base/original/edited.'})
    if digest(canonical(manifest['tasks']))!=before_tests:raise RuntimeError('Oracle definitions changed')
    atomic_json(manifest_path,manifest)
    demo=read_task(task_path)['task']
    binding=next((b for b in manifest['bindings'] if b['prompt_task_sha256']==digest(canonical(demo))),None)
    if not binding:raise ValueError('Original demonstration has no exact validated binding')
    # Split is frozen before generation: first six tuning, last six check.
    edited_path=edited_path.resolve();edit=json.loads((edited_path/'edit-manifest.json').read_text())
    if edit['specification']['layers']!=list(range(18,24)):raise ValueError('This experiment freezes layers 18–23')
    historical=json.loads((runs/'3372e31e2c86493eb48fb30829105c1f'/'adapter.json').read_text())
    audit_path=Path(__file__).resolve().parents[1]/'measurements/initial-adapter-audit.json'
    audit=json.loads(audit_path.read_text())
    norms={str(step):{m['module']:m['delta_frobenius_norm']for m in next(a for a in audit if a['checkpoint'].endswith('checkpoint-'+str(step)))['modules']}for step in(21,42,63)}
    run_id=uuid.uuid4().hex
    plan={'schema_version':2,'selection':'Finite declared greedy loop; tuning improvement and check confirmation; no holdout',
          'tasks':tasks,'edit_layers':list(range(18,24)),
          'original_adapter_path':config['locate']['adapter_path'],'edited_adapter_path':str(edited_path),
          'expected_base_content_sha256':historical['source']['base_content_sha256'],
          'expected_original_content_sha256':historical['adapter_source']['content_sha256'],
          'development_manifest_sha256':digest(manifest_path.read_bytes()),'manifest_path':str(manifest_path.resolve()),
          'new_generations':240,'edit_manifest_sha256':edit['manifest_sha256'],'audited_norms':norms,
          'audit_sha256':digest(audit_path.read_bytes()),'artifacts_dir':str((Path('weights/edit-loop')/run_id).resolve()),
          'stages':['checkpoints 21/42/63/final','strength 0.5/0.25/0','attention vs MLP, then greedy single layers','two separate down_proj direction projections','fresh-process winner verification'],
          'acceptance':'Lexicographic (functional, strict) improvement on six tuning tasks; check tuple must not regress. Check is reused for confirmation, not untouched holdout.'}
    directory=runs/run_id;directory.mkdir()
    atomic_json(directory/'request.json',{'schema_version':1,'kind':'persistent-edit-experiment','task':demo,
         'config':config,'execution_roles':['adapter'],'experiment_plan':plan})
    atomic_json(directory/'run.json',{'id':run_id,'kind':'persistent-edit-experiment',
         'title':'Weight-edit loop: checkpoints → scalars → projections','status':'prepared',
         'created_at':time.time(),'error':None})
    return directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('config.local.toml'))
    parser.add_argument('--edited-adapter',type=Path,default=Path('weights/programmed-zero-layers-18-23-v1'))
    parser.add_argument('--manifest',type=Path,default=Path('evaluation/development-oracles.json'))
    parser.add_argument('--task',type=Path,default=Path('examples/qwen-coding-regression/task.json'))
    parser.add_argument('--launch',type=Path,help='Launch a prepared directory after offline scoring refresh')
    args=parser.parse_args()
    if args.execution:
        from weight_space_lab.execution import prepare
        if args.pack:
            import tomllib
            cfg = tomllib.loads(args.execution.read_text())
            if (args.execution.resolve().parent / cfg['task_pack']).resolve() != args.pack.resolve():
                parser.error('--pack differs from the execution descriptor')
        print(json.dumps(prepare(args.execution, args.workspace), indent=2))
    elif args.pack:
        parser.error('--pack requires --execution; legacy preparation remains unchanged')
    elif args.launch:
        from .runner import launch
        print(launch(args.launch))
    else:print(prepare(args.config.resolve(),args.edited_adapter,args.manifest,args.task))


if __name__=='__main__':main()
