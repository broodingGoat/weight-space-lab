"""Matched-input NNsight comparison of a saved edit and its actual parent."""
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

from .core import atomic_json, build_prompt, digest
from .experiment_view import candidate, saved_response


def trace_request(directory, source, report, candidate_id, task_id, specification):
    if report.get('status') != 'complete':
        raise ValueError('Select a completed edit experiment')
    selected = candidate(report, candidate_id)
    parent_id = (selected or {}).get('spec', {}).get('parent') if (selected or {}).get('spec') else None
    parent = candidate(report, parent_id)
    if not selected or selected['category'] != 'programmed_edit' or parent is None:
        raise ValueError('Select a programmed edit with a recorded parent')
    task = next((t for t in source['experiment_plan']['tasks'] if t['id'] == task_id), None)
    if task is None or task_id not in report['tuning_ids'] + report['check_ids']:
        raise ValueError('Only this experiment’s development tasks can be traced')
    if not isinstance(specification, dict) or set(specification) - {'capture_layers', 'last_tokens'}:
        raise ValueError('Unknown saved-candidate trace option')
    layer_count = json.loads((Path(source['config']['models']['base']['path']) / 'config.json').read_text())['num_hidden_layers']
    layers = specification.get('capture_layers', list(range(max(0, min(16, layer_count - 1)), min(26, layer_count))))
    if layers == 'all':
        layers = list(range(layer_count))
    last = specification.get('last_tokens', 8)
    if (not isinstance(layers, list) or not layers or len(set(layers)) != len(layers) or
            any(type(n) is not int or not 0 <= n < layer_count for n in layers) or type(last) is not int or not 1 <= last <= 32):
        raise ValueError('Use unique valid capture layers and 1–32 final input positions')
    sources = {}
    responses = {}
    for label, entry in [('parent', parent), ('candidate', selected)]:
        path = Path(entry['adapter_path'])
        hashes = {name: digest((path / name).read_bytes()) for name in ('adapter_model.safetensors', 'adapter_config.json')}
        if hashes['adapter_model.safetensors'] != entry['weight_sha256']:
            raise ValueError('Saved adapter changed: ' + entry['candidate_id'])
        cell = next(c for c in entry['cells'] if c['task_id'] == task_id)
        response = saved_response(directory.parent, cell)
        if not response.get('generation_profile_verified') or not response.get('generated_token_ids'):
            raise ValueError('Saved generation profile or first response token is missing')
        if response['adapter_source']['files'].get('adapter_config.json') != hashes['adapter_config.json']:
            raise ValueError('Adapter configuration changed since generation')
        if response['adapter_source']['files'].get('adapter_model.safetensors') != hashes['adapter_model.safetensors']:
            raise ValueError('Adapter weights differ from saved generation')
        responses[label] = response
        sources[label] = {'candidate_id': entry['candidate_id'], 'path': str(path), 'files': hashes,
                          'response_run_id': cell['run_id'], 'response_sha256': digest(json.dumps(response, sort_keys=True).encode()),
                          'first_token_id': response['generated_token_ids'][0]}
    a, b = responses['parent'], responses['candidate']
    for key in ('input_token_ids', 'rendered_prompt_sha256', 'generation_config', 'versions', 'python', 'gpu', 'tokenizer_sha256'):
        if a[key] != b[key]:
            raise ValueError('Saved parent/candidate do not have matched inputs/runtime: ' + key)
    if a['source']['content_sha256'] != b['source']['content_sha256']:
        raise ValueError('Saved parent/candidate base differs')
    tokens = a['input_token_ids']
    return {'schema_version': 1, 'kind': 'candidate-trace', 'parent_run_id': directory.name,
            'task': task['task'], 'task_id': task_id, 'config': source['config'], 'execution_roles': ['adapter'],
            'expected_versions': a['versions'], 'expected_python': a['python'], 'expected_gpu': a['gpu'],
            'expected_base_sha256': a['source']['content_sha256'], 'expected_tokenizer_sha256': a['tokenizer_sha256'],
            'expected_prompt_sha256': a['rendered_prompt_sha256'],
            'trace_plan': {'sources': sources, 'capture_layers': sorted(layers),
                           'positions': list(range(max(0, len(tokens) - last), len(tokens))),
                           'input_token_ids': tokens, 'continuation': 'prompt', 'continuation_tokens': 0,
                           'tolerance': {'atol': .001, 'rtol': .001}, 'top_k': 10}}


def run_capture(model, tokenizer, inputs, request, select, progress, output):
    import torch
    from nnsight import NNsight
    from .activation import capture, comparison_rows, module_targets, probability_rows
    plan = request['trace_plan']
    report = {'schema_version': 1, 'status': 'running', 'engine': 'nnsight',
              'engine_version': importlib.metadata.version('nnsight'), 'plan': plan, 'controls': {},
              'weight_files_modified': False, 'activation_patching': False, 'base_layers_bypassed': False,
              'labels': {k: v['candidate_id'] for k, v in plan['sources'].items()},
              'interpretation': 'Saved parent versus saved edited adapter on identical prompt tokens. Observational, not a causal attribution or generated answer.'}
    targets = module_targets(model, plan['capture_layers'])
    started = time.monotonic()
    def plain():
        return model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].detach().float().cpu()
    def check(name, a, b):
        passed = bool(torch.isfinite(a).all() and torch.isfinite(b).all() and torch.allclose(a, b, **plan['tolerance']))
        report['controls'][name] = {'passed': passed, 'max_absolute_logit_difference': float((a - b).abs().max())}
        atomic_json(output, report)
        if not passed:
            raise ValueError('Saved-candidate trace control failed: ' + name)
    def argmax(label, logits):
        passed = int(logits.argmax(-1)) == plan['sources'][label]['first_token_id']
        report['controls'][label + '_argmax_matches_saved_generation'] = {'passed': passed}
        if not passed:
            raise ValueError(label + ' next-token argmax differs from saved generation')
    try:
        if inputs['input_ids'][0].tolist() != plan['input_token_ids']:
            raise ValueError('Trace input differs from the frozen prompt')
        with torch.inference_mode():
            select('parent')
            progress('Trace probe: ordinary parent forward')
            before = plain()
            argmax('parent', before)
            wrapped = NNsight(model)
            full, full_logits = capture(wrapped, targets, inputs, plan['positions'])
            check('unchanged_trace_matches_plain', before, full_logits)
            progress('Tracing configured saved candidate on the same input tokens')
            select('candidate')
            changed = plain()
            argmax('candidate', changed)
            values, logits = capture(wrapped, targets, inputs, plan['positions'])
            check('candidate_trace_matches_plain', changed, logits)
            progress('Trace probe: restored parent forward')
            select('parent')
            check('restored_matches_original', before, plain())
            report['rows'] = comparison_rows(full, values, targets)
            report['next_token'] = probability_rows(full_logits, logits, tokenizer, plan['top_k'])
            report['tokens'] = [{'position': p, 'token_id': int(inputs['input_ids'][0, p]),
                                 'text': tokenizer.decode([int(inputs['input_ids'][0, p])]), 'region': 'prompt'} for p in plan['positions']]
        report.update(status='complete', elapsed_seconds=round(time.monotonic() - started, 3))
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        select('parent')
        report['scales_restored'] = True
        atomic_json(output, report)
    return report


def generate(request, output, progress_path):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    from .worker import fingerprint
    def progress(message):
        atomic_json(progress_path, {'role': 'adapter', 'message': message})
        print(message, flush=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA/BF16 required')
    if (platform.python_version() != request['expected_python'] or torch.cuda.get_device_name(0) != request['expected_gpu'] or
            any(importlib.metadata.version(k) != v for k, v in request['expected_versions'].items())):
        raise ValueError('Runtime differs from saved candidate generation')
    path = Path(request['config']['models']['base']['path'])
    if fingerprint(path, progress)['content_sha256'] != request['expected_base_sha256']:
        raise ValueError('Pinned base changed')
    if digest((path / 'tokenizer.json').read_bytes()) != request['expected_tokenizer_sha256']:
        raise ValueError('Tokenizer changed')
    for source in request['trace_plan']['sources'].values():
        if any(digest((Path(source['path']) / name).read_bytes()) != sha for name, sha in source['files'].items()):
            raise ValueError('Saved adapter changed after preview')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': build_prompt(request['task'])}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(rendered, return_tensors='pt', add_special_tokens=False)
    if digest(rendered.encode()) != request['expected_prompt_sha256'] or inputs['input_ids'][0].tolist() != request['trace_plan']['input_token_ids']:
        raise ValueError('Saved prompt tokenization changed')
    progress('Loading pinned base and two saved adapters in NF4/BF16')
    base = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    sources = request['trace_plan']['sources']
    model = PeftModel.from_pretrained(base, sources['parent']['path'], adapter_name='parent', is_trainable=False, local_files_only=True)
    model.load_adapter(sources['candidate']['path'], adapter_name='candidate', is_trainable=False, local_files_only=True)
    def select(label):
        model.set_adapter(label)
        model.requires_grad_(False)
        model.eval()
    run_capture(model, tokenizer, inputs.to('cuda'), request, select, progress, output)
    progress('Saved-candidate activation comparison saved')
