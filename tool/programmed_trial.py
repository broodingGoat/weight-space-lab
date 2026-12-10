"""Evaluate one model-programmed adapter through the existing durable runner."""
import argparse
import copy
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .core import atomic_json, digest
from .edit_loop import accept
from .programmer_artifact import file_hash


def replay_state(source, directory):
    """Reuse immutable anchors/program evidence, never previous candidate responses."""
    report=json.loads((source/'experiment.json').read_text())
    anchors=[c for c in report['ledger']if c.get('imported_from_experiment')]
    expected=set(report.get('reference_ids',('base','final','checkpoint-21','scale-0p5')))
    if {c['candidate_id']for c in anchors}!=expected:
        raise ValueError('Programmed trial replay is missing its original anchors')
    report.update(status='prepared',ledger=anchors,cells=[cell for c in anchors for cell in c['cells']],
                  controls={},best_candidate_id='scale-0p5',
                  best_adapter_path=next(c['adapter_path']for c in anchors if c['candidate_id']=='scale-0p5'))
    for key in ('fresh_verification','verification_candidate_id','focus_candidate_id'):
        report.pop(key,None)
    for row in anchors:
        score_id=row.get('reused_from')or row['candidate_id']
        shutil.copy2(source/(score_id+'-scores.json'),directory/(score_id+'-scores.json'))
    atomic_json(directory/'experiment.json',report)


def prepare(source, adapter, session, *, candidate_id='programmer-001', extra_reference_ids=()):
    source, adapter, session = map(lambda p: Path(p).resolve(), (source, adapter, session))
    request = json.loads((source/'request.json').read_text())
    prior = json.loads((source/'experiment.json').read_text())
    reference_ids=list(dict.fromkeys(('base','final','checkpoint-21','scale-0p5',*extra_reference_ids)))
    if not re.fullmatch(r'[A-Za-z0-9_-]+',candidate_id) or candidate_id in reference_ids:
        raise ValueError('Use a new valid candidate identity')
    if any(not any(c['candidate_id']==name for c in prior['ledger'])for name in reference_ids):
        raise ValueError('A requested reference candidate is missing')
    manifest = json.loads((adapter/'edit-manifest.json').read_text())
    composed=manifest.get('spec',{}).get('provenance',{}).get('method')=='composition'
    if manifest['weight_sha256'] != file_hash(adapter/'adapter_model.safetensors'):
        raise ValueError('Candidate identity changed')
    parent_id=manifest.get('spec',{}).get('parent','final')
    parent=next((c for c in prior['ledger']if c['candidate_id']==parent_id),None)
    original=next(c for c in prior['ledger']if c['candidate_id']=='final')
    if parent is None or parent_id not in reference_ids:
        raise ValueError('Candidate parent must be a reused reference')
    parent_hash=manifest.get('parent_weight_sha256')
    if parent_hash and parent.get('weight_sha256')!=parent_hash:
        raise ValueError('Candidate parent hash differs from the saved reference')
    directory = source.parent/uuid.uuid4().hex
    directory.mkdir()
    request['experiment_plan']['trial'] = {'adapter_path':str(adapter),'weight_sha256':manifest['weight_sha256'],
        'config_sha256':manifest['config_sha256'],'session_path':str(session),'incumbent_id':'scale-0p5',
        'candidate_id':candidate_id, 'max_new_generations':24,
        'original_weight_sha256':original.get('weight_sha256'),
        'parent_id':parent_id,'parent_adapter_path':parent['adapter_path'],
        'parent_weight_sha256':parent.get('weight_sha256'),
        'edit_manifest_file_sha256':file_hash(adapter/'edit-manifest.json'),
        'selection':'Strict lexicographic tuning improvement versus existing half-strength baseline, with no check regression. A tie is not accepted.'}
    request['experiment_plan']['edited_adapter_path'] = str(adapter)
    request['experiment_plan']['edit_manifest_sha256'] = manifest.get('manifest_sha256')
    request['experiment_plan']['edit_layers'] = manifest.get('spec',{}).get('layers',[])
    request['experiment_plan']['selection'] = 'One composition of existing edits, confirmed against the half-strength incumbent'if composed else'One model-generated edit, confirmed against the existing half-strength incumbent'
    request['experiment_plan']['acceptance'] = request['experiment_plan']['trial']['selection']
    request['parent_run_id'] = source.name
    request['experiment_plan']['stages'] = ['Reuse saved anchors','Evaluate one composed adapter'if composed else'Evaluate one external-programmer edit','Fresh-process reproduction']
    request['experiment_plan']['new_generations'] = 24
    report = {'schema_version':1,'status':'prepared','category':'composed_adapter_trial'if composed else'external_programmed_adapter_trial',
        'reference_ids':reference_ids,
        'tuning_ids':prior['tuning_ids'],'check_ids':prior['check_ids'],'holdout_used':False,
        'privacy_retention':'unverified','cells':[],'ledger':[], 'controls':{},
        'best_candidate_id':'scale-0p5','best_adapter_path':next(c['adapter_path']for c in prior['ledger']if c['candidate_id']=='scale-0p5'),
        'selection_policy':request['experiment_plan']['trial']['selection'],
        'interpretation':'Historical controls are reused; one composition of existing edits is evaluated.'if composed else'Historical controls are reused; one new model-generated non-scalar adapter edit is evaluated.',
        'programmer':{'model':'gpt-6-astra','reasoning_effort':'max','session_id':session.name,
            'api_turns':[], 'programs':[], 'no_gradient_trial':True,'write_scope':'LoRA A/B; base matrices read-only'}}
    if composed:
        report['programmer']['evidence_note']='Prior Astra inspection/edit evidence reused. This combined candidate was requested by the user and composed locally; no new API call.'
    elif parent_id!='final':
        report['programmer']['evidence_note']=f'This model-written edit starts from saved {parent_id}, preserving its earlier changes. Original inherited weights and parent adapter remain separate, immutable references.'
    for name in reference_ids:
        row = copy.deepcopy(next(c for c in prior['ledger']if c['candidate_id']==name))
        row['accepted'] = name=='scale-0p5'
        row['imported_from_experiment'] = source.name
        report['ledger'].append(row);report['cells'].extend(row['cells'])
        score_id=row.get('reused_from')or name
        shutil.copy2(source/(score_id+'-scores.json'),directory/(score_id+'-scores.json'))
    for turn in sorted(session.glob('turn-*')):
        receipt=json.loads((turn/'receipt.json').read_text())
        report['programmer']['api_turns'].append({k:v for k,v in receipt.items()if k not in ('response_id',)})
        if (turn/'program.py').is_file():
            item={'turn':turn.name,'code':(turn/'program.py').read_text(),'program_sha256':digest((turn/'program.py').read_bytes())}
            if (turn/'execution.json').is_file():item['execution']=json.loads((turn/'execution.json').read_text())
            report['programmer']['programs'].append(item)
    atomic_json(directory/'request.json',request)
    atomic_json(directory/'experiment.json',report)
    atomic_json(directory/'run.json',{'id':directory.name,'kind':'persistent-edit-experiment',
        'title':'Combined edit · half-strength + Astra'if composed else f'OpenAI programmer · edit of {parent_id}'if parent_id!='final'else'OpenAI programmer · non-scalar adapter edit','status':'prepared','created_at':time.time(),'error':None})
    return directory


def generate(request,output,progress_path):
    import torch
    from .edit_experiment_worker import Harness
    torch.set_num_threads(2)
    plan=request['experiment_plan'];trial=plan['trial'];directory=output.parent;runs=directory.parent
    report=json.loads(output.read_text());adapter=Path(trial['adapter_path'])
    def progress(text):
        atomic_json(progress_path,{'role':'adapter','message':text});print(text,flush=True)
    def identity():
        if (file_hash(adapter/'adapter_model.safetensors')!=trial['weight_sha256'] or
                file_hash(adapter/'adapter_config.json')!=trial['config_sha256']):
            raise ValueError('Programmed adapter changed')
        if trial.get('edit_manifest_file_sha256') and file_hash(adapter/'edit-manifest.json')!=trial['edit_manifest_file_sha256']:
            raise ValueError('Programmed adapter manifest changed')
        if trial.get('parent_weight_sha256') and file_hash(Path(trial['parent_adapter_path'])/'adapter_model.safetensors')!=trial['parent_weight_sha256']:
            raise ValueError('Programmed adapter parent changed')
        if trial.get('original_weight_sha256') and file_hash(Path(plan['original_adapter_path'])/'adapter_model.safetensors')!=trial['original_weight_sha256']:
            raise ValueError('Original inherited adapter changed')
    identity()
    if any(c['candidate_id']==trial['candidate_id']for c in report['ledger']):
        raise ValueError('Partial trial already has generated evidence; inspect it rather than duplicating outputs')
    for child in runs.glob('*/request.json'):
        saved=json.loads(child.read_text())
        if saved.get('experiment_parent_id')==directory.name:
            raise ValueError('Partial child outputs exist; inspect saved evidence before recovery, rather than regenerating it')
    report['status']='running';atomic_json(output,report)
    harness=Harness(request,progress)
    cells=harness.run(trial['candidate_id'],adapter,runs,directory.name)
    score_request=directory/(trial['candidate_id']+'-score-request.json')
    score_output=directory/(trial['candidate_id']+'-scores.json')
    atomic_json(score_request,{'manifest':plan['manifest_path'],'cells':cells})
    progress('Scoring the programmed adapter in isolated CPU subprocesses')
    subprocess.run([sys.executable,'-m','tool.loop_score','--request',str(score_request),'--output',str(score_output)],check=True)
    scored=json.loads(score_output.read_text())
    for cell,result in zip(cells,scored['cells']):
        cell['score']={k:result['score'][k]for k in ('strict_pass','lenient_pass','test_sha256')}
    metric=json.loads((adapter/'edit-manifest.json').read_text())
    summary={'tuning':[sum(c['score'][key]for c in cells[:6])for key in ('lenient_pass','strict_pass')],
             'check':[sum(c['score'][key]for c in cells[6:])for key in ('lenient_pass','strict_pass')]}
    incumbent=next(c for c in report['ledger']if c['candidate_id']==trial['incumbent_id'])
    entry={'candidate_id':trial['candidate_id'],'stage':'external-programmer','category':'programmed_edit',
        'adapter_path':str(adapter),'weight_sha256':trial['weight_sha256'],'spec':metric['spec'],'cells':cells,
        'fraction_of_adapter_retained':metric['fraction_of_adapter_retained'],
        'nonzero_module_fraction':metric['nonzero_module_fraction'],**summary,'accepted':accept(summary,incumbent),
        'reused_from':None}
    report['ledger'].append(entry);report['cells'].extend(cells)
    report['focus_candidate_id']=entry['candidate_id']
    if entry['accepted']:
        report['best_candidate_id']=entry['candidate_id'];report['best_adapter_path']=str(adapter)
    atomic_json(output,report)
    (directory/'ledger.jsonl').write_text(json.dumps(entry)+'\n')
    print('TABLE '+json.dumps({k:entry[k]for k in ('candidate_id','tuning','check','fraction_of_adapter_retained','accepted')}),flush=True)
    expected={c['task_id']:json.loads(Path(c['response_path']).read_text())['generated_token_ids']for c in cells}
    del harness;gc.collect();torch.cuda.empty_cache()
    verify_request=directory/'fresh-request.json';verify_output=directory/'fresh-verification.json'
    atomic_json(verify_request,{'request':request,'adapter_path':str(adapter),'parent_id':directory.name,'expected':expected,'runs':str(runs)})
    lock_fds=[]
    for name in os.listdir('/proc/self/fd'):
        try:
            if os.readlink('/proc/self/fd/'+name).endswith(f'weight-space-lab-gpu-{os.getuid()}.lock'):lock_fds.append(int(name))
        except OSError:pass
    progress('Fresh-process reproduction of the model-programmed adapter')
    subprocess.run([sys.executable,'-m','tool.edit_experiment_worker','--verify-request',str(verify_request),
                    '--output',str(verify_output)],check=True,pass_fds=tuple(lock_fds))
    verification=json.loads(verify_output.read_text());report['fresh_verification']=verification;report['cells'].extend(verification['cells'])
    report['verification_candidate_id']=entry['candidate_id']
    identity()
    report['controls']={'fresh_process_reproduces_all_12_tasks':verification['passed'],
        'original_adapter_unchanged':file_hash(Path(plan['original_adapter_path'])/'adapter_model.safetensors')==(trial.get('original_weight_sha256')or metric['source_weight_sha256'])}
    if trial.get('parent_weight_sha256'):
        report['controls']['parent_adapter_unchanged']=file_hash(Path(trial['parent_adapter_path'])/'adapter_model.safetensors')==trial['parent_weight_sha256']
    report['status']='complete'if all(report['controls'].values())else'failed_controls'
    label='One composition of the half-strength control and Astra edit'if report['category']=='composed_adapter_trial'else'One external-model Python edit'
    report['interpretation']=label+' evaluated against reused controls. Acceptance requires tuning improvement over half-strength and no check regression. Privacy retention unmeasured.'
    atomic_json(output,report)
    if report['status']!='complete':raise RuntimeError('Programmed trial controls failed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','adapter','session'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--candidate-id',default='programmer-001')
    p.add_argument('--extra-reference',action='append',default=[])
    p.add_argument('--launch',action='store_true');args=p.parse_args()
    directory=prepare(args.source,args.adapter,args.session,candidate_id=args.candidate_id,extra_reference_ids=args.extra_reference)
    if args.launch:
        from .runner import launch
        print(launch(directory))
    else:print(directory)


if __name__=='__main__':main()
