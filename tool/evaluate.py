"""Functional scoring of saved text; candidate execution is sandbox-only."""
import datetime
import fcntl
import json
import os
from pathlib import Path

from .core import digest
from .extraction import extract, extraction_identity
from .value_codec import encode

VERSION = 'offline-functional-v1'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def test_identity(task):
    value = {key: task.get(key) for key in ('id','split','function','tests','no_mutation','unmeasured_constraints')}
    context = task_context(task)
    if context is not None:
        value['context_sha256'] = digest(context.encode('utf-8'))
    return digest(canonical(value))


def task_context(task: dict) -> str | None:
    """Task context is frozen source, never a host path or extra oracle payload."""
    from .sandbox import context_bytes
    source = task.get('context')
    context_bytes(source)
    return source


def authorize(task, allow_holdout=False, access_log=None, reason=None):
    split = task.get('split')
    if split == 'development': return
    if split != 'holdout' or not allow_holdout:
        raise PermissionError('Split refused: '+str(split))
    if not access_log or not reason or not reason.strip():
        raise PermissionError('Holdout override needs a durable access log and reason')
    record={'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'actor_uid':os.getuid(),'task_id':task['id'],'test_sha256':test_identity(task),
            'protocol':VERSION,'reason':reason,'action':'holdout_execution_authorized'}
    path=Path(access_log);path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    with os.fdopen(fd,'a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        stream.write(json.dumps(record,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())


def execute_cases(code, task, sandbox):
    cases=[]
    source = task_context(task)
    context = {'context_source': source} if source is not None else {}
    for i, case in enumerate(task['tests']):
        args,kwargs=case.get('args',[]),case.get('kwargs',{})
        actual=sandbox.run(code,task['function'],args,kwargs,**context)
        status=actual.get('status')
        if status=='infrastructure_error': verdict='infrastructure_error'
        elif status not in ('returned','exception'): verdict=status
        elif task.get('no_mutation') and (actual.get('args_after')!=encode(args) or actual.get('kwargs_after')!=encode(kwargs)):
            verdict='input_mutation'
        elif 'raises' in case:
            verdict='passed' if status=='exception' and actual.get('exception')==case['raises'] else 'expected_exception_mismatch'
        elif status=='exception': verdict='unexpected_exception'
        else: verdict='passed' if actual.get('value')==encode(case['expected']) else 'wrong_return'
        cases.append({'index':i,'verdict':verdict,'actual':actual})
        if verdict=='infrastructure_error': break
    return cases


def validate_oracle(task, sandbox, **access):
    authorize(task,**access)
    if not task.get('tests') or not task.get('reference') or not task.get('known_bad') or not task['function'].isidentifier():
        raise ValueError('Oracle needs cases, reference, known-bad solutions and valid function name')
    for case in task['tests']:
        if ('expected' in case)==('raises' in case): raise ValueError('A case needs expected OR raises')
    context = task_context(task)
    reference=execute_cases(task['reference'],task,sandbox)
    bad=[execute_cases(code,task,sandbox) for code in task['known_bad']]
    valid=(len(reference)==len(task['tests']) and all(c['verdict']=='passed' for c in reference)
           and all(any(c['verdict']!='passed' for c in result) and
                   all(c['verdict']!='infrastructure_error' for c in result) for result in bad))
    return {'task_id':task['id'],'test_sha256':test_identity(task),'valid':valid,
            'context_sha256':digest(context.encode('utf-8')) if context is not None else None,
            'validation_sha256':digest(canonical({'task':task,'validator':digest(Path(__file__).read_bytes())})),
            'reference_cases':reference,'known_bad_cases':bad}


def score(text, task, sandbox, validation, **access):
    authorize(task,**access)  # Always before extraction, not merely before exec.
    if not validation.get('valid') or validation.get('test_sha256')!=test_identity(task):
        raise ValueError('Task oracle was not validated for these exact tests')
    extracted=extract(text,task['function'])
    cases=execute_cases(extracted['code'],task,sandbox) if extracted['lenient'] else []
    infra=any(c['verdict']=='infrastructure_error' for c in cases)
    functional=(bool(cases) and len(cases)==len(task['tests']) and all(c['verdict']=='passed' for c in cases))
    return {'scorer_version':VERSION,'scorer_sha256':digest(Path(__file__).read_bytes()),
            'task_id':task['id'],'split':task['split'],'test_sha256':test_identity(task),
            'context_sha256':validation.get('context_sha256'),
            'extraction':extraction_identity(),'response_sha256':digest(text.encode()),
            'oracle_validation_sha256':validation['validation_sha256'],
            'sandbox':sandbox.identity,'extracted':extracted,'cases':cases,
            'status':'infrastructure_error' if infra else 'scored',
            'strict_pass':None if infra else bool(extracted['strict'] and functional),
            'lenient_pass':None if infra else functional,
            'unmeasured_constraints':task.get('unmeasured_constraints',[])}
