"""Bounded, auditable Responses API transport. Never executes returned Python."""
import argparse
import ast
import json
import os
import re
import shlex
import time
import urllib.error
import urllib.request
from pathlib import Path

from .core import atomic_json, digest

MODEL = 'gpt-6-astra'
MAX_TURNS = 3
MAX_ATTEMPTS = 4
MAX_OUTPUT_TOKENS = 12000


def credential(path=None):
    if path is None:
        value = os.environ.get('OPENAI_API_KEY')
    else:
        value = None
        for line in Path(path).read_text().splitlines():
            line = line.strip().removeprefix('export ')
            name, sep, text = line.partition('=')
            if sep and name.strip() == 'OPENAI_API_KEY':
                fields = shlex.split(text, comments=True)
                if len(fields) == 1:
                    value = fields[0]
    if not value:
        raise ValueError('No usable OPENAI_API_KEY; credentials are never saved in the experiment')
    return value


def python_block(answer):
    blocks = re.findall(r'^```python\s*\n(.*?)^```\s*$', answer, re.M | re.S)
    if len(blocks) != 1:
        raise ValueError('Expected exactly one Python block')
    ast.parse(blocks[0])
    return blocks[0]


def save_result(directory, receipt, result):
    atomic_json(directory / 'response.json', result)
    answer = ''.join(part.get('text', '') for item in result.get('output', [])
                     if item.get('type') == 'message' for part in item.get('content', [])
                     if part.get('type') == 'output_text')
    (directory / 'answer.md').write_text(answer)
    receipt.update(status=result.get('status', 'unknown'), response_id=result.get('id'),
                   returned_model=result.get('model'), usage=result.get('usage'),
                   incomplete_details=result.get('incomplete_details'),
                   answer_sha256=digest(answer.encode()), finished_at=time.time())
    if result.get('status') == 'completed' and not (result.get('model') == MODEL or str(result.get('model','')).startswith(MODEL+'-')):
        receipt['status']='provider_model_mismatch'
    if receipt['status'] == 'completed':
        try:
            code = python_block(answer)
            (directory / 'program.py').write_text(code)
            receipt['program_sha256'] = digest(code.encode())
        except (ValueError, SyntaxError):
            receipt['program_extraction'] = 'no_single_valid_python_block'
    return receipt


def recover_turn(directory, key_path=None):
    """One read-only poll of an existing response; never a new generation call."""
    directory=Path(directory).resolve()
    receipt=json.loads((directory/'receipt.json').read_text())
    response_id=receipt.get('response_id','')
    if not re.fullmatch(r'resp_[A-Za-z0-9_-]+',response_id):
        raise ValueError('No valid saved response ID to recover')
    request=urllib.request.Request('https://api.openai.com/v1/responses/'+response_id,
                                  headers={'Authorization':'Bearer '+credential(key_path)})
    with urllib.request.urlopen(request,timeout=30) as response:
        result=json.load(response)
    if result.get('id')!=response_id:
        raise ValueError('Recovered response identity mismatch')
    if result.get('status') in ('queued','in_progress'):
        receipt.update(status=result['status'],last_polled_at=time.time())
    else:
        save_result(directory,receipt,result)
    atomic_json(directory/'receipt.json',receipt)
    if receipt.get('budget_file') and receipt.get('budget_call_id'):
        from .programmer_budget import settle
        settle(Path(receipt['budget_file']), receipt['budget_call_id'], receipt)
    return {'directory':str(directory),**receipt}


def request_turn(session, prompt, key_path=None, continue_after_failed=False, max_output_tokens=MAX_OUTPUT_TOKENS, budget_file=None):
    if budget_file is None:
        raise ValueError("A cumulative --budget-file is required before Astra requests")
    budget_file = Path(budget_file).resolve()
    session = Path(session).resolve()
    session.mkdir(parents=True, exist_ok=True)
    # Exclusive reservation also prevents an accidental concurrent duplicate call.
    existing = sorted(session.glob('turn-[0-9][0-9][0-9]'))
    if len(existing) >= MAX_ATTEMPTS or max_output_tokens not in (12000, 32768):
        raise ValueError('Initial trial API attempt/token budget exhausted')
    history = []
    completed = 0
    continuation_id = None
    for directory in existing:
        receipt = json.loads((directory / 'receipt.json').read_text())
        if receipt['status'] != 'completed':
            if continue_after_failed and receipt['status']=='incomplete' and receipt.get('response_id'):
                continuation_id=receipt['response_id']
                continue
            if continue_after_failed and receipt['status'] in ('network_error_or_timeout', 'provider_error') and not receipt.get('response_id'):
                continue
            raise ValueError('An earlier API attempt is incomplete; inspect it before another request')
        completed += 1
        if receipt.get('response_id'):
            continuation_id=receipt['response_id']
        history.extend([{'role': 'user', 'content': (directory / 'prompt.txt').read_text()},
                        {'role': 'assistant', 'content': (directory / 'answer.md').read_text()}])
    if completed >= MAX_TURNS:
        raise ValueError('Completed programmer turn budget exhausted')
    if continuation_id:
        history=[]
    history.append({'role': 'user', 'content': prompt})
    body = {'model': MODEL, 'instructions': 'Answer the user\'s request.',
            'input': history, 'tools': [], 'store': True, 'background': True,
            'reasoning': {'effort': 'max'}, 'max_output_tokens': max_output_tokens}
    if continuation_id:
        body['previous_response_id']=continuation_id
    encoded = json.dumps(body, ensure_ascii=False).encode()
    if len(encoded) > 200_000:
        raise ValueError('Initial trial input budget exceeded')
    key = credential(key_path)
    directory = session / f'turn-{len(existing)+1:03d}'
    directory.mkdir()
    atomic_json(directory / 'request.json', body)
    (directory / 'prompt.txt').write_text(prompt)
    receipt = {'status': 'requesting', 'model': MODEL, 'reasoning_effort': 'max',
               'request_sha256': digest(encoded), 'started_at': time.time(),
               'max_output_tokens': max_output_tokens, 'native_tools': [],
               'weight_edit_executed': False, 'automatic_retries': False,
               'provider_storage': True, 'background': True,
               'continued_after_reviewed_failure': continue_after_failed}
    # UTF-8 bytes conservatively bound byte-tokenized input. Include previous
    # context reservations because previous_response_id hides that input here.
    from .programmer_budget import reserve, settle
    previous_bound = 0
    for old in existing:
        old_receipt = json.loads((old / "receipt.json").read_text())
        previous_bound += old_receipt.get("reserved_input_tokens", 200_000) + old_receipt.get("max_output_tokens", 32768)
    input_bound = len(encoded) + previous_bound + 1024
    call_id = reserve(budget_file, MODEL, input_bound, max_output_tokens)
    receipt.update(budget_file=str(budget_file), budget_call_id=call_id, reserved_input_tokens=input_bound)
    atomic_json(directory / 'receipt.json', receipt)
    request = urllib.request.Request('https://api.openai.com/v1/responses', data=encoded,
                                    headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.load(response)
        receipt['response_id'] = result.get('id')
        receipt['status'] = result.get('status', 'unknown')
        atomic_json(directory / 'receipt.json', receipt)
        while result.get('status') in ('queued', 'in_progress'):
            if time.time() - receipt['started_at'] > 900:
                cancel = urllib.request.Request('https://api.openai.com/v1/responses/' + result['id'] + '/cancel',
                                                data=b'{}', headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
                with urllib.request.urlopen(cancel, timeout=30) as response:
                    result = json.load(response)
                break
            time.sleep(3)
            poll = urllib.request.Request('https://api.openai.com/v1/responses/' + result['id'],
                                          headers={'Authorization': 'Bearer ' + key})
            with urllib.request.urlopen(poll, timeout=30) as response:
                result = json.load(response)
            receipt.update(status=result.get('status'), last_polled_at=time.time())
            atomic_json(directory / 'receipt.json', receipt)
        save_result(directory, receipt, result)
        settle(budget_file, call_id, receipt)
    except urllib.error.HTTPError as exc:
        try:
            error = json.loads(exc.read()).get('error', {})
        except (ValueError, AttributeError):
            error = {}
        receipt.update(status='provider_error', http_status=exc.code,
                       error_code=error.get('code'), error_type=error.get('type'), finished_at=time.time())
    except (urllib.error.URLError, TimeoutError) as exc:
        receipt.update(status='network_error_or_timeout', exception_type=type(exc).__name__, finished_at=time.time())
    finally:
        atomic_json(directory / 'receipt.json', receipt)
    return {'directory': str(directory), **receipt}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path)
    p.add_argument('--prompt', type=Path)
    p.add_argument('--recover-turn', type=Path)
    p.add_argument('--key-file', type=Path)
    p.add_argument('--continue-after-failed', action='store_true')
    p.add_argument('--budget-file', type=Path, help='Existing cumulative campaign ledger; required for new requests')
    p.add_argument('--max-output-tokens', type=int, choices=(12000,32768), default=MAX_OUTPUT_TOKENS)
    args = p.parse_args()
    if args.recover_turn:
        print(json.dumps(recover_turn(args.recover_turn,args.key_file)))
        return
    if not args.session or not args.prompt:
        p.error('Provide --session and --prompt, or --recover-turn')
    print(json.dumps(request_turn(args.session, args.prompt.read_text(), args.key_file, args.continue_after_failed,args.max_output_tokens,args.budget_file)))


if __name__ == '__main__':
    main()
