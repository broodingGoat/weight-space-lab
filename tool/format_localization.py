"""Bounded, no-gradient localization of the saved response-format regression."""
import argparse
import copy
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .core import atomic_json, build_prompt, digest
from .edit_loop import PROJECTIONS
from .programmer_artifact import file_hash


def prepare(source, candidate_id='scale-0p5'):
    source = Path(source).resolve()
    prior = json.loads((source / 'experiment.json').read_text())
    request = json.loads((source / 'request.json').read_text())
    if prior.get('status') != 'complete':
        raise ValueError('Use a completed source experiment')
    entries = {c['candidate_id']: c for c in prior['ledger']}
    selected = entries[candidate_id]
    plan = request['experiment_plan']
    tasks = plan['tasks']
    if len(tasks) != 12 or [t['id'] for t in tasks] != prior['tuning_ids'] + prior['check_ids']:
        raise ValueError('Expected the frozen six tuning and six check tasks')
    manifest = json.loads(Path(plan['manifest_path']).read_text())
    development = {t['id'] for t in manifest['tasks'] if t['split'] == 'development'}
    if any(t['id'] not in development for t in tasks):
        raise ValueError('Localization refuses tasks outside development')
    saved = {}
    for name in ('base', candidate_id):
        saved[name] = {}
        for cell in entries[name]['cells']:
            response_path = source.parent / cell['run_id'] / (cell['role'] + '.json')
            response = json.loads(response_path.read_text())
            if not response.get('generation_profile_verified'):
                raise ValueError('Unverified saved generation')
            saved[name][cell['task_id']] = {'path': str(response_path), 'sha256': file_hash(response_path),
                'input_token_ids': response['input_token_ids'], 'first_token_id': response['generated_token_ids'][0],
                'tokenizer_sha256': response['tokenizer_sha256'], 'rendered_prompt_sha256': response['rendered_prompt_sha256'],
                'versions': response['versions'], 'python': response['python'], 'gpu': response['gpu'],
                'generation_config': response['generation_config']}
    for task in tasks:
        a, b = (saved[n][task['id']] for n in ('base', candidate_id))
        for key in ('input_token_ids', 'tokenizer_sha256', 'rendered_prompt_sha256', 'versions', 'python', 'gpu', 'generation_config'):
            if a[key] != b[key]:
                raise ValueError('Reference inputs/runtime differ: ' + key)
    adapter = Path(selected['adapter_path'])
    if file_hash(adapter / 'adapter_model.safetensors') != selected['weight_sha256']:
        raise ValueError('Saved adapter changed')
    base = Path(request['config']['models']['base']['path'])
    audit_files = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'chat_template.jinja')
    audit = {name: file_hash(base / name) for name in audit_files if (base / name).is_file()}
    frozen = copy.deepcopy(request)
    # Discard prior edit-loop dispatch; this job never exports adapter weights.
    frozen['kind'] = 'format-localization'
    frozen['execution_roles'] = ['adapter']
    frozen['parent_run_id'] = source.name
    frozen['task'] = {'title': 'Fence localization · half-strength adapter',
                      'implementation_task': 'Locate the saved response-format regression', 'constraints': []}
    frozen.pop('reuse_from', None)
    frozen['experiment_plan'] = {k: v for k, v in plan.items() if k in
        ('tasks', 'manifest_path', 'expected_base_content_sha256', 'original_adapter_path', 'audited_norms')}
    frozen['format_plan'] = {'candidate_id': candidate_id, 'adapter_path': str(adapter),
        'weight_sha256': selected['weight_sha256'], 'config_sha256': file_hash(adapter / 'adapter_config.json'),
        'identity_files': audit, 'saved': saved, 'layer_count': json.loads((base / 'config.json').read_text())['num_hidden_layers'],
        'manifest_sha256': file_hash(Path(plan['manifest_path'])),
        'refine_max_layers': 3, 'generation_max_candidates': 3, 'max_new_responses': 24,
        'selection': 'Rank on six tuning prompts only. Generate top three reversible scale interventions. Check one only if tuning strict improves without functional regression.',
        'interventions': 'Base-output block patch on prompt positions; separately disable adapter contribution at one block, attention/MLP, or projection. Never bypass base layers.',
        'patch_warning': 'A restoring base activation can compensate for upstream damage; it does not identify the original faulty weights.',
        'holdout_used': False, 'external_model_calls': 0}
    directory = source.parent / uuid.uuid4().hex
    directory.mkdir()
    atomic_json(directory / 'request.json', frozen)
    atomic_json(directory / 'run.json', {'id': directory.name, 'kind': frozen['kind'], 'title': frozen['task']['title'],
        'status': 'prepared', 'created_at': time.time(), 'error': None})
    return directory


def first_tensor(value):
    return value[0] if isinstance(value, tuple) else value


@contextmanager
def capture_outputs(targets, values):
    handles = []
    try:
        for key, module in targets.items():
            def hook(_, args, out, key=key):
                values[key] = first_tensor(out).detach().cpu().clone()
            handles.append(module.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def patch_prompt(module, donor, prompt_length):
    """Replace only shared prompt positions; never supply any answer activations."""
    def hook(_, args, output):
        tensor = first_tensor(output)
        if donor.ndim != tensor.ndim or donor.shape[0] != tensor.shape[0] or donor.shape[-1] != tensor.shape[-1]:
            raise ValueError('Patch activation shape mismatch')
        if tensor.shape[1] < prompt_length or donor.shape[1] != prompt_length:
            raise ValueError('Patch requires the complete shared prompt, without a KV cache')
        result = tensor.clone()
        result[:, :prompt_length] = donor.to(device=tensor.device, dtype=tensor.dtype)
        return (result, *output[1:]) if isinstance(output, tuple) else result
    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def token_measure(logits, fence_ids, bare_ids):
    import torch
    p = torch.log_softmax(logits.float().flatten(), dim=-1)
    fence = torch.logsumexp(p[list(fence_ids)], 0)
    bare = torch.logsumexp(p[list(bare_ids)], 0)
    top = int(p.argmax())
    return {'fence_first_probability': float(fence.exp()), 'bare_first_probability': float(bare.exp()),
            'fence_minus_bare_log_odds': float(fence - bare), 'argmax_id': top,
            'argmax_is_fence_start': top in fence_ids}


def summarize(rows):
    return {'mean_log_odds_gain': sum(r['log_odds_gain'] for r in rows) / len(rows),
            'fence_first_argmax_count': sum(r['argmax_is_fence_start'] for r in rows), 'tasks': len(rows)}


def ranked(rows):
    # A deterministic ranking of diagnostic signals, not a repair verdict.
    return sorted(rows, key=lambda r: (-r['mean_log_odds_gain'], r['id']))


def generate(request, output, progress_path):
    import torch
    from .ablation import AdapterScales
    from .edit_experiment_worker import Harness
    torch.set_num_threads(2)
    plan = request['format_plan']
    directory, runs = output.parent, output.parent.parent
    if output.exists() and json.loads(output.read_text()).get('cells'):
        raise ValueError('Partial generated evidence exists; inspect and account before preparing a new job')
    def progress(message):
        atomic_json(progress_path, {'role': 'adapter', 'message': message})
        print(message, flush=True)
    report = {'schema_version': 1, 'status': 'running', 'category': 'format_localization', 'cells': [],
        'layer_screen': [], 'projection_screen': [], 'generation_results': [], 'controls': {},
        'holdout_used': False, 'privacy_retention': 'unmeasured', 'external_model_calls': 0,
        'weight_files_modified': False, 'activation_patch_backend': 'pytorch-forward-hooks',
        'interpretation': plan['patch_warning'], 'tuning_ids': [t['id'] for t in request['experiment_plan']['tasks'][:6]],
        'check_ids': [t['id'] for t in request['experiment_plan']['tasks'][6:]], 'plan': plan}
    def save():
        atomic_json(output, report)
    def control(name, a, b):
        good = bool(torch.isfinite(a).all() and torch.isfinite(b).all() and torch.allclose(a, b, atol=.001, rtol=.001))
        report['controls'][name] = {'passed': good, 'max_absolute_logit_difference': float((a-b).abs().max())}
        save()
        if not good:
            raise ValueError('Localization control failed: ' + name)
    base_path = Path(request['config']['models']['base']['path'])
    for name, checksum in plan['identity_files'].items():
        if file_hash(base_path / name) != checksum:
            raise ValueError('Base tokenizer/template identity changed: ' + name)
    adapter = Path(plan['adapter_path'])
    if file_hash(Path(request['experiment_plan']['manifest_path'])) != plan['manifest_sha256']:
        raise ValueError('Frozen development evaluator changed')
    def artifact_check():
        if file_hash(adapter / 'adapter_model.safetensors') != plan['weight_sha256'] or file_hash(adapter / 'adapter_config.json') != plan['config_sha256']:
            raise ValueError('Selected adapter changed')
    artifact_check()
    for role in plan['saved'].values():
        for response in role.values():
            if file_hash(Path(response['path'])) != response['sha256']:
                raise ValueError('Saved response changed')
    harness = Harness(request, progress)
    harness.load(adapter)
    baseline_saved = plan['saved'][plan['candidate_id']]
    for task in request['experiment_plan']['tasks']:
        row = baseline_saved[task['id']]
        rendered, inp = harness.inputs[task['id']]
        if inp['input_ids'][0].tolist() != row['input_token_ids'] or digest(rendered.encode()) != row['rendered_prompt_sha256']:
            raise ValueError('Prompt/template no longer matches saved input')
        if harness.options['generation_config'].to_dict() != row['generation_config']:
            raise ValueError('Greedy generation profile changed')
        if harness.versions != row['versions'] or platform.python_version() != row['python'] or torch.cuda.get_device_name(0) != row['gpu']:
            raise ValueError('Runtime differs from frozen reference')
    tokenizer = harness.tokenizer
    opening_strings = ('```python\n', '```py\n', '\n```python\n', '\n\n```python\n')
    openings = {s: tokenizer.encode(s, add_special_tokens=False) for s in opening_strings}
    # Newline is not itself a fence. Rank the direct fence-start token(s); report
    # whitespace alternatives separately and confirm compliance by full generation.
    fence_ids = sorted({openings[s][0] for s in opening_strings[:2]})
    bare_ids = sorted({baseline_saved[t]['first_token_id'] for t in report['tuning_ids']})
    if set(fence_ids) & set(bare_ids):
        raise ValueError('Fence and saved bare-code start token sets overlap')
    special = {s: tokenizer.encode(s, add_special_tokens=False) for s in ('<|im_start|>', '<|im_end|>', '\n', '\n\n')}
    report['identity_audit'] = {'files': plan['identity_files'], 'all_12_prompts_match_saved': True,
        'saved_tokenizer_matches_current': all(v['tokenizer_sha256'] == plan['identity_files']['tokenizer.json'] for v in baseline_saved.values()),
        'special_token_ids': special, 'opening_sequences': openings, 'fence_first_ids': fence_ids, 'bare_first_ids': bare_ids,
        'embedding_lm_head_or_tokenizer_edits': False,
        'note': 'Canonical pinned base tokenizer/template; selected adapter contains A/B only, no embedding or LM-head writes.'}
    if not report['identity_audit']['saved_tokenizer_matches_current']:
        raise ValueError('Saved tokenizer fingerprint differs')
    from safetensors import safe_open
    with safe_open(str(adapter / 'adapter_model.safetensors'), framework='pt', device='cpu') as stream:
        if any(not key.endswith(('.lora_A.weight', '.lora_B.weight')) for key in stream.keys()):
            raise ValueError('Unexpected adapter tensor outside audited A/B scope')
    blocks = harness.model.get_base_model().model.layers
    if len(blocks) != plan['layer_count']:
        raise ValueError('Layer count differs')
    scales = AdapterScales(harness.model)
    def forward(task_id):
        inp = harness.inputs[task_id][1].to('cuda')
        with torch.inference_mode():
            logits = harness.model(**inp, use_cache=False, logits_to_keep=1).logits[0, -1].detach().float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite logits')
        return logits
    donors, original, base_logits = {}, {}, {}
    for task_id in report['tuning_ids']:
        progress('Verify matched inputs and capture base block outputs · ' + task_id)
        donors[task_id] = {}
        with harness.model.disable_adapter(), capture_outputs(dict(enumerate(blocks)), donors[task_id]):
            base_logits[task_id] = forward(task_id)
        original[task_id] = forward(task_id)
        for label, logits in [('base', base_logits[task_id]), (plan['candidate_id'], original[task_id])]:
            if int(logits.argmax()) != plan['saved'][label][task_id]['first_token_id']:
                raise ValueError('First-token replay differs: ' + label + ' ' + task_id)
        control('no_op_capture_' + task_id, base_logits[task_id], _base_forward(harness.model, forward, task_id))
    report['anchors'] = {task: {'base': token_measure(base_logits[task], fence_ids, bare_ids),
        'selected_adapter': token_measure(original[task], fence_ids, bare_ids)} for task in report['tuning_ids']}
    save()
    def screen(identifier, operation, layer, scope='all', projections=None):
        values = []
        for task_id in report['tuning_ids']:
            if operation == 'base_activation_patch':
                ctx = patch_prompt(blocks[layer], donors[task_id][layer], len(baseline_saved[task_id]['input_token_ids']))
            else:
                ctx = scales.scaled([layer], 0., scope, projections)
            with ctx:
                logits = forward(task_id)
            if operation == 'base_activation_patch' and layer == len(blocks)-1:
                control('final_block_patch_matches_base_' + task_id, base_logits[task_id], logits)
            measure = token_measure(logits, fence_ids, bare_ids)
            measure.update(task_id=task_id, log_odds_gain=measure['fence_minus_bare_log_odds'] - report['anchors'][task_id]['selected_adapter']['fence_minus_bare_log_odds'])
            values.append(measure)
        return {'id': identifier, 'operation': operation, 'layer': layer, 'scope': scope,
                'projections': projections, 'per_task': values, **summarize(values)}
    for layer in range(len(blocks)):
        progress(f'Screen block {layer+1}/{len(blocks)} · adapter switch and base activation replacement')
        report['layer_screen'].append(screen(f'layer-{layer}-adapter-off', 'adapter_off', layer))
        report['layer_screen'].append(screen(f'layer-{layer}-base-patch', 'base_activation_patch', layer))
        save()
    # Two adapter-contribution candidates, plus an independent compensation point.
    # Final-block replacement copies the base final state by construction and is
    # retained as a positive control, not a target-selection discovery.
    layer_off = ranked([r for r in report['layer_screen'] if r['operation'] == 'adapter_off'])
    patches = ranked([r for r in report['layer_screen'] if r['operation'] == 'base_activation_patch' and r['layer'] != len(blocks)-1])
    selected_layers = list(dict.fromkeys([r['layer'] for r in layer_off[:2]] + [patches[0]['layer']]))[:plan['refine_max_layers']]
    report['refined_layers'] = selected_layers
    report['selection_note'] = 'Two best adapter-off blocks plus best non-final base-patch block; six tuning tasks only. Positive log-odds gain is a screening signal, not strict success.'
    for layer in selected_layers:
        for scope in ('attention', 'mlp'):
            progress(f'Narrow layer {layer} · {scope} adapter updates off')
            report['projection_screen'].append(screen(f'layer-{layer}-{scope}-off', 'adapter_off', layer, scope))
        for projection in PROJECTIONS:
            progress(f'Narrow layer {layer} · {projection} adapter update off')
            report['projection_screen'].append(screen(f'layer-{layer}-{projection}-off', 'adapter_off', layer, projections=[projection]))
        save()
    for task_id in report['tuning_ids']:
        control('restored_after_screen_' + task_id, original[task_id], forward(task_id))
        with harness.model.disable_adapter(), patch_prompt(blocks[0], donors[task_id][0], len(baseline_saved[task_id]['input_token_ids'])):
            control('base_self_patch_' + task_id, base_logits[task_id], forward(task_id))
    scales.assert_restored()
    # No generated response uses activation replacement. Confirm the top actual
    # adapter-contribution interventions, which are compatible with later edits.
    pool = ranked(layer_off + report['projection_screen'])
    selected = pool[:plan['generation_max_candidates']]
    report['generation_selection'] = [r['id'] for r in selected]
    all_tasks = harness.plan['tasks']
    def evaluate(spec, tasks, partition):
        harness.plan['tasks'] = tasks
        with scales.scaled([spec['layer']], 0., spec['scope'], spec['projections']):
            cells = harness.run(spec['id'], adapter, runs, directory.name,
                intervention={'operation': 'adapter_off', 'layer': spec['layer'], 'scope': spec['scope'], 'projections': spec['projections'],
                              'baseline_adapter_weight_sha256': plan['weight_sha256'], 'persistent_weight_edit': False})
        report['cells'].extend(cells)
        save()
        req, scored = directory / (spec['id']+'-'+partition+'-request.json'), directory / (spec['id']+'-'+partition+'-scores.json')
        atomic_json(req, {'manifest': request['experiment_plan']['manifest_path'], 'cells': cells})
        progress('Isolated functional and format scoring · ' + spec['id'] + ' · ' + partition)
        subprocess.run([sys.executable, '-m', 'tool.loop_score', '--request', str(req), '--output', str(scored)], check=True)
        results = json.loads(scored.read_text())['cells']
        counts = {'functional': sum(r['score']['lenient_pass'] for r in results), 'format': sum(r['score']['extracted']['strict'] for r in results),
                  'strict': sum(r['score']['strict_pass'] for r in results), 'tasks': len(results)}
        item = {'id': spec['id'], 'partition': partition, 'intervention': {k: spec[k] for k in ('layer', 'scope', 'projections')},
                'counts': counts, 'score_file': scored.name, 'cells': cells}
        report['generation_results'].append(item)
        print('TABLE ' + json.dumps({k: item[k] for k in ('id', 'partition', 'counts')}), flush=True)
        save()
        return item
    for spec in selected:
        evaluate(spec, all_tasks[:6], 'tuning')
    qualifying = [r for r in report['generation_results'] if r['counts']['functional'] == 6 and r['counts']['strict'] > 0]
    if qualifying:
        best = sorted(qualifying, key=lambda r: (-r['counts']['strict'], r['id']))[0]
        evaluate(next(s for s in selected if s['id'] == best['id']), all_tasks[6:], 'check')
    harness.plan['tasks'] = all_tasks
    for task_id in report['tuning_ids']:
        control('restored_after_generation_' + task_id, original[task_id], forward(task_id))
    artifact_check()
    scales.assert_restored()
    report['controls']['source_adapter_unchanged'] = {'passed': True}
    report['controls']['tokenizer_template_unchanged'] = {'passed': all(file_hash(base_path / n) == sha for n, sha in plan['identity_files'].items())}
    report['status'] = 'complete' if all(c['passed'] for c in report['controls'].values()) else 'failed_controls'
    report['new_physical_responses'] = len(report['cells'])
    report['astra_candidates'] = [{k: r[k] for k in ('id', 'layer', 'scope', 'projections', 'mean_log_odds_gain', 'fence_first_argmax_count')} for r in ranked(report['projection_screen'])[:8]]
    report['interpretation'] = 'Measured intervention candidates for a subsequent Astra edit; no persistent repair yet. Full generated scores override first-token ranking. Base patches identify compensation points, not necessarily faulty weights.'
    save()
    if report['status'] != 'complete':
        raise ValueError('Localization controls failed')


def _base_forward(model, forward, task_id):
    with model.disable_adapter():
        return forward(task_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--candidate', default='scale-0p5')
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    directory = prepare(args.source, args.candidate)
    print(directory)
    if args.launch:
        from .runner import launch
        print(launch(directory))


if __name__ == '__main__':
    main()
