"""Read saved experiment evidence without generating or executing model code."""
import json
import re
from pathlib import Path

from .core import digest
from .evaluate import test_identity


def candidate(report, candidate_id):
    return next((c for c in report['ledger'] if c['candidate_id'] == candidate_id), None)


def saved_response(runs, cell):
    if not re.fullmatch(r'[0-9a-f]{32}', cell['run_id']) or cell['role'] not in ('base', 'adapter'):
        raise ValueError('Invalid saved response identity')
    return json.loads((Path(runs) / cell['run_id'] / (cell['role'] + '.json')).read_text())


def task_comparison(directory, request, report, candidate_id, task_id):
    selected = candidate(report, candidate_id)
    if selected is None:
        raise ValueError('Candidate is not in this experiment')
    task = next((t for t in request['experiment_plan']['tasks'] if t['id'] == task_id), None)
    if task is None or task_id not in report['tuning_ids'] + report['check_ids']:
        raise ValueError('Only this experiment’s development tasks can be inspected')
    manifest_path = Path(request['experiment_plan']['manifest_path'])
    if digest(manifest_path.read_bytes()) != request['experiment_plan']['development_manifest_sha256']:
        raise ValueError('Saved development oracle manifest changed')
    oracle = next(t for t in json.loads(manifest_path.read_text())['tasks']
                  if t['id'] == task_id and t['split'] == 'development')
    variants = []
    for variant_id in dict.fromkeys(['base', 'final', candidate_id]):
        entry = candidate(report, variant_id)
        if entry is None:
            continue
        cell = next((c for c in entry.get('cells', []) if c['task_id'] == task_id), None)
        if cell is None:
            continue
        response = saved_response(directory.parent, cell)
        score_id = entry.get('reused_from') or variant_id
        if not re.fullmatch(r'[A-Za-z0-9_-]+', score_id):
            raise ValueError('Invalid score identity')
        score_path = directory / (score_id + '-scores.json')
        score = next(s['score'] for s in json.loads(score_path.read_text())['cells']
                     if s['task_id'] == task_id and s['run_id'] == cell['run_id'])
        if (score['response_sha256'] != digest(response['raw_response'].encode()) or
                score['test_sha256'] != cell['score']['test_sha256'] or
                score['test_sha256'] != test_identity(oracle) or
                any(score[k] != cell['score'][k] for k in ('strict_pass', 'lenient_pass'))):
            raise ValueError('Saved score, response, or test identity differs from the ledger')
        cases = []
        for result in score['cases']:
            expected = oracle['tests'][result['index']]
            cases.append({**result, 'input': {'args': expected.get('args', []), 'kwargs': expected.get('kwargs', {})},
                          'expected': {'raises': expected['raises']} if 'raises' in expected else {'value': expected['expected']}})
        extraction = score['extracted']
        if extraction['strict']:
            format_reason = 'One Python code fence with no surrounding prose; function contract satisfied.'
        elif extraction.get('origin') == 'whole_bare_source' and extraction['lenient']:
            format_reason = 'Missing the requested Python code fence; response is bare Python.'
        elif extraction['lenient']:
            format_reason = 'Code was extracted, but the exact fence/no-prose contract was not satisfied.'
        else:
            format_reason = 'Extraction failed: ' + extraction['reason'].replace('_', ' ')
        variants.append({'candidate_id': variant_id, 'run_id': cell['run_id'], 'role': cell['role'],
                         'raw_response': response['raw_response'], 'code': extraction.get('code'),
                         'functional_pass': score['lenient_pass'], 'format_pass': extraction['strict'],
                         'strict_pass': score['strict_pass'], 'format_reason': format_reason,
                         'cases': cases, 'unmeasured_constraints': score.get('unmeasured_constraints', []),
                         'provenance': {k: score[k] for k in ('response_sha256', 'test_sha256', 'scorer_sha256', 'extraction')},
                         'score_file_sha256': digest(score_path.read_bytes())})
    return {'task_id': task_id, 'task': task['task'], 'partition': 'tuning' if task_id in report['tuning_ids'] else 'check',
            'variants': variants, 'evaluation': 'Saved functional evaluation; no tests or model inference rerun.'}
