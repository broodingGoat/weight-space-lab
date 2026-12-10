"""Score all saved outputs offline; no model import or generation."""
import argparse
import collections
import json
from pathlib import Path

from .core import atomic_json, digest
from .evaluate import canonical, score, validate_oracle, test_identity, VERSION
from .extraction import extraction_identity
from .sandbox import Sandbox, SandboxUnavailable


def inventory(runs):
    """Account for physical outputs and historical reference aliases separately."""
    entries=[]
    for directory in sorted(Path(runs).iterdir()):
        if not directory.is_dir(): continue
        # Reserved API transcript container, not a Qwen generation directory.
        # Any direct generation marker still takes the normal fail-closed path.
        if directory.name == 'programmer-sessions' and not any((directory/name).exists() for name in
                ('request.json','run.json','base.json','inherited.json','adapter.json','ablation.json')):
            continue
        request_path=directory/'request.json'
        try:
            request=json.loads(request_path.read_text())
            task=request['task'];task_hash=digest(canonical(task))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            entries.append({'run_id':directory.name,'accounting':'malformed_request','reason':str(exc)});continue
        if request.get('kind') == 'paired-conditions':
            # Paired outputs are physical answers, each with two required scores.
            # They must never disappear from an inventory just because they do
            # not use the legacy base.json/adapter.json filenames.
            for path in sorted((directory / 'cells').glob('**/response.json')):
                try:
                    row = json.loads(path.read_text())
                    if not isinstance(row['raw_response'], str):
                        raise ValueError('Response must be text')
                    entries.append({'run_id': directory.name, 'artifact': str(path.relative_to(directory)),
                        'case_id': row['condition'] + ':' + row['case_id'], 'raw_response': row['raw_response'],
                        'accounting': 'paired_scoring_required', 'generation_profile_verified': row.get('generation_profile_verified') is True})
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    entries.append({'run_id': directory.name, 'artifact': str(path.relative_to(directory)),
                                    'accounting': 'malformed_output', 'reason': str(exc)})
            continue
        for role in ('base','inherited','adapter'):
            path=directory/(role+'.json')
            if path.exists():
                try:
                    row=json.loads(path.read_text())
                    if not isinstance(row['raw_response'],str): raise ValueError('Response must be text')
                    entries.append({'run_id':directory.name,'artifact':path.name,'case_id':role,
                                    'task_sha256':task_hash,'raw_response':row['raw_response'],
                                    'generation_profile_verified':row.get('generation_profile_verified') is True,
                                    'termination':row.get('termination')})
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    entries.append({'run_id':directory.name,'artifact':path.name,'accounting':'malformed_output','reason':str(exc)})
            elif role in request.get('reuse_from',{}):
                entries.append({'run_id':directory.name,'case_id':role,'accounting':'historical_reference',
                                'source_run_id':request['reuse_from'][role]})
        path=directory/'ablation.json'
        if path.exists():
            try:
                sweep=json.loads(path.read_text())
                for case in sweep['cases']:
                    if not isinstance(case['raw_response'],str): raise ValueError('Response must be text')
                    entries.append({'run_id':directory.name,'artifact':'ablation.json','case_id':case['id'],
                                    'task_sha256':task_hash,'raw_response':case['raw_response'],
                                    'generation_profile_verified':sweep.get('status')=='complete' and len(sweep.get('controls',{}))==3 and all(sweep['controls'].values()),
                                    'termination':case.get('termination'),
                                    'intervention':{k:case[k] for k in ('label','disabled_layers','target_layers','multiplier','modules') if k in case}})
            except (OSError,ValueError,KeyError,TypeError) as exc:
                entries.append({'run_id':directory.name,'artifact':'ablation.json','accounting':'malformed_output','reason':str(exc)})
    return entries


def run(runs, manifest_path, output, *, allow_holdout=False, access_log=None, reason=None, sandbox=None):
    output=Path(output)
    if (output.parent/'request.json').exists():
        raise ValueError('Do not write evaluation reports inside historical run directories')
    if output.exists():
        try: prior=json.loads(output.read_text())
        except (OSError,ValueError): raise ValueError('Refusing to overwrite a non-evaluation file')
        if prior.get('protocol')!=VERSION or prior.get('generation_performed') is not False:
            raise ValueError('Refusing to overwrite a non-evaluation file')
    manifest=json.loads(Path(manifest_path).read_text())
    tasks={t['id']:t for t in manifest['tasks']}
    if len(tasks)!=len(manifest['tasks']): raise ValueError('Duplicate task IDs')
    bindings={b['prompt_task_sha256']:b['task_id'] for b in manifest['bindings']}
    if len(bindings)!=len(manifest['bindings']): raise ValueError('Duplicate prompt bindings')
    rows=inventory(runs)
    if any(row.get('accounting') == 'paired_scoring_required' for row in rows):
        raise ValueError('Paired outputs require lab execution score and the paired generation gate; legacy single-oracle accounting is refused')
    for row in rows:
        directory=Path(runs)/row['run_id']
        request=directory/'request.json'
        if request.is_file(): row['request_sha256']=digest(request.read_bytes())
        if row.get('artifact') and (directory/row['artifact']).is_file():
            row['artifact_sha256']=digest((directory/row['artifact']).read_bytes())
    report={'schema_version':1,'protocol':VERSION,'manifest_sha256':digest(Path(manifest_path).read_bytes()),
            'extraction':extraction_identity(),'generation_performed':False,
            'validations':{},'scores':{},'entries':rows,'new_generation_gate_passed':False}
    access={'allow_holdout':allow_holdout,'access_log':access_log,'reason':reason}
    sandbox=sandbox or Sandbox()
    try:
        report['sandbox']=sandbox.check()
    except SandboxUnavailable as exc:
        report.update(status='sandbox_unavailable',error=str(exc))
        for row in rows:
            if 'raw_response' in row: row['accounting']='infrastructure_blocked';row.pop('raw_response')
        atomic_json(Path(output),report)
        return report
    # Validate all eligible declared oracles, including the full development suite.
    for task_id,task in tasks.items():
        try: report['validations'][task_id]=validate_oracle(task,sandbox,**access)
        except PermissionError: report['validations'][task_id]={'valid':False,'refused_split':task.get('split')}
        atomic_json(Path(output),report)
    for row in rows:
        if 'raw_response' not in row: continue
        task_id=bindings.get(row['task_sha256'])
        if task_id not in tasks:
            row['accounting']='missing_oracle';row.pop('raw_response');continue
        task=tasks[task_id];row['task_id']=task_id
        if task['split']!='development' and not (task['split']=='holdout' and allow_holdout):
            row['accounting']='holdout_refused' if task['split']=='holdout' else 'split_refused';row.pop('raw_response');continue
        validation=report['validations'][task_id]
        if not validation.get('valid'):
            row['accounting']='invalid_oracle';row.pop('raw_response');continue
        text=row.pop('raw_response')
        # Execution can be reused across identical content; every provenance alias
        # retains its own controlled/uncontrolled label and truncation status.
        key=digest(canonical({'response':digest(text.encode()),'task':test_identity(task),
                              'extraction':extraction_identity(),'sandbox':sandbox.identity,
                              'oracle_validation':validation['validation_sha256']}))
        if key in report['scores']:
            row.update(accounting='duplicate',score_id=key)
        else:
            try: result=score(text,task,sandbox,validation,**access)
            except PermissionError as exc:
                row.update(accounting='split_refused',reason=str(exc));continue
            report['scores'][key]=result
            row.update(accounting='scored' if result['status']=='scored' else 'infrastructure_blocked',score_id=key)
        row['evidence_scope']='controlled_saved_generation' if row['generation_profile_verified'] else 'descriptive_only_unverified_profile'
        atomic_json(Path(output),report)
    failures=[r for r in rows if r.get('accounting') not in ('scored','duplicate','historical_reference','holdout_refused','split_refused')]
    report['accounting_counts']=dict(collections.Counter(r['accounting'] for r in rows))
    report['new_generation_gate_passed']=not failures and all(v.get('valid') for t,v in report['validations'].items() if tasks[t]['split']=='development')
    report['status']='complete' if report['new_generation_gate_passed'] else 'blocked'
    report['score_counts']={key:sum(s[key] is True for s in report['scores'].values()) for key in ('strict_pass','lenient_pass')}
    report['interpretation']='Counts are unique saved responses, not distinct tasks or a coding capability estimate. Historical/unverified references remain labeled. No privacy-retention measurement yet.'
    report['report_sha256']=digest(canonical(report))
    archive=output.with_name(output.stem+'-'+report['report_sha256']+'.json')
    if archive.exists():
        if json.loads(archive.read_text())!=report: raise ValueError('Report archive identity collision')
    else: atomic_json(archive,report)
    atomic_json(Path(output),report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=Path('runs'))
    parser.add_argument('--manifest',type=Path,default=Path('evaluation/development-oracles.json'))
    parser.add_argument('--output',type=Path,default=Path('runs/offline-evaluation.json'))
    parser.add_argument('--allow-holdout',action='store_true')
    parser.add_argument('--access-log',type=Path)
    parser.add_argument('--reason')
    args=parser.parse_args()
    if args.allow_holdout and (not args.access_log or not args.reason): parser.error('Holdout override requires --access-log and --reason')
    report=run(args.runs,args.manifest,args.output,allow_holdout=args.allow_holdout,access_log=args.access_log,reason=args.reason)
    print(json.dumps({k:report.get(k) for k in ('status','accounting_counts','score_counts','new_generation_gate_passed','error')},indent=2))
    raise SystemExit(0 if report.get('new_generation_gate_passed') else 1)


if __name__=='__main__': main()
