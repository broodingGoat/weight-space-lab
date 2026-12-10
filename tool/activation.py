"""Local NNsight captures on identical tokens, with unmodified-forward controls."""
from __future__ import annotations

import importlib.metadata
import json
import re
import time
from pathlib import Path

from .ablation import AdapterScales, carry_ablation
from .core import atomic_json, digest


def trace_request(parent, source_request, specification):
    if not isinstance(specification, dict) or set(specification) - {'intervention', 'capture_layers', 'last_tokens', 'continuation', 'continuation_tokens'}:
        raise ValueError('Unknown trace configuration fields')
    request = carry_ablation(parent, source_request, specification.get('intervention', {
        'layers': list(range(18, 24)), 'modules': 'all', 'operation': 'disable', 'grouping': 'together'}))
    plan = request['ablation_plan']
    if len(plan['groups']) != 1:
        raise ValueError('Activation comparison needs exactly one intervention case')
    layers = specification.get('capture_layers', list(range(plan['layer_count'])))
    if (not isinstance(layers, list) or not layers or len(set(layers)) != len(layers) or
            any(type(n) is not int or not 0 <= n < plan['layer_count'] for n in layers)):
        raise ValueError('Capture layers must be unique valid zero-based indices')
    last = specification.get('last_tokens', 8)
    count = specification.get('continuation_tokens', 0)
    mode = specification.get('continuation', 'prompt')
    if type(last) is not int or not 1 <= last <= 32:
        raise ValueError('Capture between 1 and 32 final input positions')
    if type(count) is not int or not 0 <= count <= 32 or mode not in ('prompt', 'base', 'adapter'):
        raise ValueError('Select prompt, saved base, or saved adapter continuation, at most 32 tokens')
    if mode == 'prompt' and count != 0 or mode != 'prompt' and count == 0:
        raise ValueError('Prompt uses zero continuation tokens; saved continuations use 1–32')
    continuation = [] if mode == 'prompt' else parent['results'][mode]['generated_token_ids'][:count]
    if len(continuation) != count:
        raise ValueError('Requested continuation exceeds saved output length')
    tokens = request['expected_input_token_ids'] + continuation
    positions = list(range(max(0, len(tokens) - last), len(tokens)))
    request.update(kind='trace', trace_plan={
        'intervention': plan['specification'], 'case': plan['groups'][0],
        'capture_layers': sorted(layers), 'positions': positions, 'continuation': mode,
        'continuation_tokens': count, 'input_token_ids': tokens,
        'input_sha256': digest(json.dumps(tokens).encode()),
        'tolerance': {'atol': 0.001, 'rtol': 0.001},
        'top_k': 10,
    })
    return request


def first_tensor(value):
    return value[0] if isinstance(value, (tuple, list)) else value


def module_targets(model, layers):
    targets = []
    names = dict(model.named_modules())
    for layer in layers:
        matches = [name for name in names if re.search(rf'(?:^|\.)layers\.{layer}$', name)]
        if len(matches) != 1:
            raise ValueError(f'Cannot uniquely resolve decoder layer {layer}')
        root = matches[0]
        for suffix, kind in (('.self_attn', 'attention'), ('.mlp', 'mlp'), ('', 'residual')):
            path = root + suffix
            if path not in names:
                raise ValueError(f'Missing capture module {path}')
            targets.append((path, layer, kind))
    return targets


def capture(wrapped, targets, inputs, positions):
    import nnsight
    envoys = []
    for name, _, _ in targets:
        module = wrapped
        for part in name.split('.'):
            module = getattr(module, part)
        envoys.append((name, module))
    # Access in forward order: attention, MLP, then enclosing decoder output.
    with wrapped.trace(**inputs, use_cache=False, logits_to_keep=1):
        values = nnsight.save({name: first_tensor(module.output)[:, positions, :].detach().float().cpu()
                              for name, module in envoys})
        logits = wrapped.output.logits[:, -1, :].detach().float().cpu().save()
    return values, logits


def comparison_rows(full, changed, targets):
    import torch
    rows = []
    for name, layer, kind in targets:
        a, b = full[name], changed[name]
        if a.shape != b.shape or a.ndim != 3 or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError('Invalid captured activation shape or nonfinite values')
        an, bn = a.norm(dim=-1)[0], b.norm(dim=-1)[0]
        delta = (b-a).norm(dim=-1)[0]
        cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1)[0]
        rows.append({'module_path': name, 'layer': layer, 'kind': kind,
                     'shape': list(a.shape), 'full_l2': an.tolist(), 'candidate_l2': bn.tolist(),
                     'delta_l2': delta.tolist(), 'relative_l2': (delta/an.clamp_min(1e-12)).tolist(),
                     'cosine_similarity': cosine.tolist()})
    return rows


def probability_rows(full, changed, tokenizer, top_k):
    import torch
    a, b = full.softmax(-1)[0], changed.softmax(-1)[0]
    ids = sorted(set(a.topk(top_k).indices.tolist() + b.topk(top_k).indices.tolist()),
                 key=lambda i: max(float(a[i]), float(b[i])), reverse=True)
    rows = [{'token_id': i, 'token': tokenizer.decode([i]), 'full_probability': float(a[i]),
             'candidate_probability': float(b[i]), 'probability_delta': float(b[i]-a[i])} for i in ids]
    mid = (a+b)/2
    eps = 1e-30
    js = .5*((a*(a.clamp_min(eps).log()-mid.clamp_min(eps).log())).sum()+
             (b*(b.clamp_min(eps).log()-mid.clamp_min(eps).log())).sum())
    return {'rows': rows, 'full_argmax_id': int(a.argmax()), 'candidate_argmax_id': int(b.argmax()),
            'jensen_shannon_nats': float(js),
            'full_entropy_nats': float(-(a*a.clamp_min(eps).log()).sum()),
            'candidate_entropy_nats': float(-(b*b.clamp_min(eps).log()).sum())}


def run_trace(model, tokenizer, inputs, request, progress, output_path):
    import torch
    from nnsight import NNsight
    plan = request['trace_plan']
    report = {'schema_version': 1, 'status': 'running', 'engine': 'nnsight',
              'engine_version': importlib.metadata.version('nnsight'), 'plan': plan,
              'controls': {}, 'weight_files_modified': False, 'base_layers_bypassed': False,
              'activation_patching': False,
              'interpretation': 'Matched-input observational comparison under a reversible LoRA-scale intervention. Not a causal explanation, free-generation test, or correctness result.'}
    started = time.monotonic()
    targets = module_targets(model, plan['capture_layers'])
    scales = AdapterScales(model)
    tolerance = plan['tolerance']
    if inputs['input_ids'][0].tolist() != plan['input_token_ids']:
        raise ValueError('Trace input differs from saved exact token sequence')
    report['tokens'] = [{'position': p, 'token_id': int(inputs['input_ids'][0,p]),
                         'text': tokenizer.decode([int(inputs['input_ids'][0,p])]),
                         'region': 'prompt' if p < len(request['expected_input_token_ids']) else 'supplied continuation'}
                        for p in plan['positions']]
    report['source'] = {'base_sha256': request['expected_sources']['base'],
                        'adapter_sha256': request['expected_adapter_content_sha256'],
                        'prompt_sha256': request['expected_rendered_prompt_sha256']}
    report['original_scales'] = {name: dict(values) for name, _, _, values in scales.modules}
    def plain():
        return model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].detach().float().cpu()
    def assert_control(name, a, b):
        maximum = float((a-b).abs().max())
        passed = bool(torch.isfinite(a).all() and torch.isfinite(b).all() and torch.allclose(a,b,**tolerance))
        report['controls'][name] = {'passed': passed, 'max_absolute_logit_difference': maximum}
        atomic_json(output_path, report)
        if not passed:
            raise ValueError(f'Trace compatibility control failed: {name}')
    try:
        with torch.inference_mode():
            progress('Trace probe: ordinary full-adapter forward')
            before = plain()
            wrapped = NNsight(model)
            progress('Trace probe: unchanged NNsight forward and selected captures')
            full, full_logits = capture(wrapped, targets, inputs, plan['positions'])
            assert_control('unchanged_trace_matches_plain', before, full_logits)
            if not plan['continuation_tokens']:
                report['controls']['prompt_argmax_matches_saved_generation'] = {
                    'passed': int(before.argmax(-1)) == request['expected_full_adapter_token_ids'][0]}
                if not report['controls']['prompt_argmax_matches_saved_generation']['passed']:
                    raise ValueError('Prompt next-token prediction differs from saved greedy generation')
            case = plan['case']
            progress('Tracing configured adapter intervention on the same input tokens')
            with scales.scaled(case['target_layers'], case['multiplier'], case['modules'], case.get('projections')) as affected:
                candidate_plain = plain()
                candidate, candidate_logits = capture(wrapped, targets, inputs, plan['positions'])
            report['affected_modules'] = affected
            assert_control('candidate_trace_matches_plain', candidate_plain, candidate_logits)
            progress('Trace probe: restored full-adapter forward')
            scales.assert_restored()
            restored = plain()
            assert_control('restored_matches_original', before, restored)
            report['rows'] = comparison_rows(full, candidate, targets)
            report['next_token'] = probability_rows(full_logits, candidate_logits, tokenizer, plan['top_k'])
        report.update(status='complete', scales_restored=True,
                      elapsed_seconds=round(time.monotonic()-started,3),
                      peak_allocated_vram_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None)
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        scales.assert_restored()
        report["scales_restored"] = True
        atomic_json(output_path, report)
    return report
