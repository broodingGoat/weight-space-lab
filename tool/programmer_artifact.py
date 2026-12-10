"""Trusted validation/export of untrusted sandbox tensor proposals."""
import json
import math
import re
from pathlib import Path

from .core import atomic_json, digest
from .evaluate import canonical


def file_hash(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def validate_config(config: dict) -> None:
    """Norms and exports share the same ordinary, uniform-rank LoRA contract."""
    if config.get('peft_type') != 'LORA' or config.get('bias', 'none') != 'none' or any(
            config.get(k) for k in ('use_dora', 'use_rslora', 'modules_to_save', 'rank_pattern', 'alpha_pattern')):
        raise ValueError('Ordinary uniform-rank LoRA is required')
    rank, alpha = config.get('r'), config.get('lora_alpha')
    if type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError('LoRA rank and alpha must be finite and valid')


def module_norms(tensors: dict, config: dict) -> dict[str, float]:
    """Compute effective BA Frobenius norms on CPU without materializing BA."""
    import torch
    validate_config(config)
    suffix = '.lora_A.weight'
    modules = sorted(name.removesuffix(suffix) for name in tensors if name.endswith(suffix))
    expected = {module + part for module in modules for part in (suffix, '.lora_B.weight')}
    if not modules or set(tensors) != expected:
        raise ValueError('Adapter must contain complete ordinary LoRA A/B pairs')
    norms = {}
    for module in modules:
        a, b = tensors[module + suffix], tensors[module + '.lora_B.weight']
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != config['r'] or b.shape[1] != config['r']
                or not all(a.shape) or not all(b.shape) or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
            raise ValueError('Invalid or nonfinite LoRA tensor pair: ' + module)
        a, b = a.double(), b.double()
        squared = (b.T @ b * (a @ a.T).T).sum().item()
        if not math.isfinite(squared):
            raise ValueError('Nonfinite effective update norm')
        norms[module] = abs(config['lora_alpha'] / config['r']) * math.sqrt(max(0., squared))
    return norms


def validate_norms(norms: dict, modules: set[str]) -> None:
    if not modules or not isinstance(norms, dict) or set(norms) != modules or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in norms.values()):
        raise ValueError('Invalid audited parent/reference update norms')


def export(source, work, destination, reference_norms=None, provenance=None, *, parent_id='final', write_scope='B', reference_adapter=None):
    if write_scope not in ("B", "A+B"):
        raise ValueError("Write scope must be B or explicitly A+B")
    if reference_adapter is not None and reference_norms is not None:
        raise ValueError('Choose a reference adapter or legacy audited norms, not both')
    import torch
    from safetensors.torch import load_file, save_file
    torch.set_num_threads(1)
    source, work, destination = map(lambda p: Path(p).resolve(), (source, work, destination))
    if destination.exists() or source in destination.parents or destination in source.parents:
        raise ValueError('A new artifact directory outside the original adapter is required')
    before = file_hash(source / 'adapter_model.safetensors')
    config_bytes = (source / 'adapter_config.json').read_bytes()
    parent_manifest_path = source / 'edit-manifest.json'
    parent_manifest_hash = None
    parent_norms = None
    if parent_manifest_path.is_file():
        parent_manifest_hash = file_hash(parent_manifest_path)
        parent_manifest = json.loads(parent_manifest_path.read_text())
        signed = dict(parent_manifest)
        claimed = signed.pop('manifest_sha256', None)
        if (claimed != digest(canonical(signed)) or parent_manifest['weight_sha256'] != before
                or parent_manifest['config_sha256'] != digest(config_bytes)):
            raise ValueError('Source adapter manifest is not bound to its weights/config')
        parent_norms = parent_manifest['module_update_norms']
        if parent_manifest.get('spec', {}).get('id', parent_id) != parent_id:
            raise ValueError('Source manifest candidate identity differs from parent')
    elif reference_norms is not None and parent_id != 'final':
        raise ValueError('An edited parent requires its audited source manifest')
    config = json.loads(config_bytes)
    validate_config(config)
    original = load_file(source / 'adapter_model.safetensors', device='cpu')
    modules = {name.removesuffix('.lora_A.weight') for name in original if name.endswith('.lora_A.weight')}
    if parent_norms is None:
        # Legacy supplied audits remain reusable. A new root such as V1 needs no
        # experiment directory or checkpoint number: audit the actual source.
        parent_norms = reference_norms if reference_norms is not None else module_norms(original, config)
    validate_norms(parent_norms, modules)
    reference_checks = None
    if reference_adapter is not None:
        reference_adapter = Path(reference_adapter).resolve()
        reference_weight_hash = file_hash(reference_adapter / 'adapter_model.safetensors')
        reference_config_bytes = (reference_adapter / 'adapter_config.json').read_bytes()
        reference_config = json.loads(reference_config_bytes)
        if reference_adapter == source:
            reference_norms = dict(parent_norms)
        else:
            reference_tensors = load_file(reference_adapter / 'adapter_model.safetensors', device='cpu')
            reference_norms = module_norms(reference_tensors, reference_config)
            for module in modules:
                if module not in reference_norms:
                    raise ValueError('Reference adapter modules differ from source')
                for part, dimension in (('.lora_A.weight', 1), ('.lora_B.weight', 0)):
                    if reference_tensors[module + part].shape[dimension] != original[module + part].shape[dimension]:
                        raise ValueError('Reference adapter effective projection shape differs')
            del reference_tensors
        reference_checks = (reference_adapter, reference_weight_hash, reference_config_bytes)
        reference_identity = {'kind': 'reference_adapter', 'weight_sha256': reference_weight_hash,
                              'config_sha256': digest(reference_config_bytes)}
    elif reference_norms is not None:
        reference_identity = {'kind': 'legacy_audited_norms', 'norms_sha256': digest(canonical(reference_norms))}
    else:
        reference_norms = dict(parent_norms)
        reference_identity = {'kind': 'parent_adapter', 'parent_id': parent_id,
                              'weight_sha256': before, 'config_sha256': digest(config_bytes)}
    validate_norms(reference_norms, modules)
    reference_energy = sum(value * value for value in reference_norms.values())
    if not math.isfinite(reference_energy):
        raise ValueError('Nonfinite reference update energy')
    reference_identity['squared_update_norm'] = reference_energy
    tensors = dict(original)
    changes = []
    changed_modules = set()
    directory = work / 'edits'
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('No valid sandbox edit directory')
    for path in sorted(directory.iterdir()):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024**2:
            raise ValueError('Invalid sandbox edit file')
        name = path.name.removesuffix('.safetensors')
        match = re.fullmatch(r'(base_model\.model\.model\.layers\.(\d+)\.(?:mlp|self_attn)\.([a-z]+_proj))\.lora_([AB])\.weight', name)
        if not match or name not in original or path.name != name + '.safetensors':
            raise ValueError('Only known adapter A/B tensors may be edited')
        if write_scope == 'B' and match[4] != 'B':
            raise ValueError('B-only export refuses A tensor proposals')
        proposal = load_file(path, device='cpu')
        if set(proposal) != {'value'}:
            raise ValueError('Unexpected proposal tensors')
        value, old = proposal['value'], original[name]
        if value.dtype != old.dtype or value.shape != old.shape or not torch.isfinite(value).all():
            raise ValueError('Invalid edit shape/dtype or nonfinite value')
        if torch.equal(value, old):
            continue
        scale = (old.double() * value.double()).sum() / old.double().square().sum().clamp_min(1e-30)
        if (value.double() - scale * old.double()).norm() <= 1e-6 * value.double().norm().clamp_min(1e-30):
            raise ValueError('Whole-tensor scalar-only proposals are excluded')
        tensors[name] = value
        changed_modules.add(match[1])
        changes.append({'name': name, 'layer': int(match[2]), 'projection': match[3],
                        'different_elements': int((old != value).sum()),
                        'relative_parameter_l2_change': float((value.double()-old.double()).norm() / old.double().norm().clamp_min(1e-30))})
    if not changes:
        raise ValueError('No numerical edit was proposed')
    norms = dict(parent_norms)
    if not changed_modules.issubset(norms):
        raise ValueError('Changed module missing from audited norms')
    scale = config['lora_alpha'] / config['r']
    for module in changed_modules:
        a, b = tensors[module+'.lora_A.weight'].double(), tensors[module+'.lora_B.weight'].double()
        squared = (b.T @ b * (a @ a.T).T).sum().item()
        if not math.isfinite(squared):
            raise ValueError('Nonfinite effective update norm')
        norms[module] = abs(scale) * math.sqrt(max(0., squared))
    candidate_energy = sum(value * value for value in norms.values())
    if not math.isfinite(candidate_energy):
        raise ValueError('Nonfinite candidate update energy')
    # Source and unselected tensors are checked in the trusted host, not by the program.
    if (before != file_hash(source/'adapter_model.safetensors') or (source/'adapter_config.json').read_bytes() != config_bytes
            or (parent_manifest_hash and file_hash(parent_manifest_path) != parent_manifest_hash)):
        raise RuntimeError('Original adapter changed')
    if reference_checks is not None:
        reference_path, reference_hash, reference_bytes = reference_checks
        if (file_hash(reference_path / 'adapter_model.safetensors') != reference_hash
                or (reference_path / 'adapter_config.json').read_bytes() != reference_bytes):
            raise RuntimeError('Reference adapter changed')
    destination.mkdir(parents=True)
    save_file(tensors, destination/'adapter_model.safetensors', metadata={'format':'pt'})
    (destination/'adapter_config.json').write_bytes(config_bytes)
    reloaded = load_file(destination/'adapter_model.safetensors', device='cpu')
    if set(reloaded) != set(tensors) or any(not torch.equal(reloaded[k],v) for k,v in tensors.items()):
        raise RuntimeError('Saved adapter reload differs')
    changed_names = {x['name'] for x in changes}
    if any(not torch.equal(reloaded[k], v) for k,v in original.items() if k not in changed_names):
        raise RuntimeError('An unselected tensor changed')
    report = {'schema_version':1, 'category':'programmed_edit',
              'write_scope':write_scope,
              'spec': {'operator':'external_python', 'parent':parent_id, 'layers':sorted({x['layer'] for x in changes}),
                       'projections':sorted({x['projection'] for x in changes}), 'provenance':provenance or {}},
              'source_weight_sha256':before, 'parent_weight_sha256':before,
              'source_manifest_sha256':parent_manifest_hash,
              'weight_sha256':file_hash(destination/'adapter_model.safetensors'),
              'config_sha256':digest(config_bytes), 'changed_tensors':changes,
              'changed_tensor_count':len(changes), 'module_update_norms':norms,
              'fraction_of_adapter_retained':candidate_energy / reference_energy if reference_energy > 0 else None,
              'retention_reference':reference_identity,
              'retention_unmeasured_reason':None if reference_energy > 0 else 'Reference adapter has zero update energy; the ratio is undefined.',
              'retention_metric':'Squared effective-update norms relative to the explicitly recorded reference. Magnitude, not capability retention.',
              'nonzero_module_fraction':sum(x>0 for x in norms.values())/len(norms),
              'source_unchanged':True, 'unselected_tensors_unchanged':True,
              'base_weights_modified':False, 'gradient_fitting_performed':False,
              'scope_note':'Model-generated Python edits LoRA A/B only; narrower than full-matrix weight-space programming.'}
    report['manifest_sha256'] = digest(canonical(report))
    atomic_json(destination/'edit-manifest.json',report)
    return report


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','work','destination','provenance'):
        p.add_argument('--'+name,type=Path,required=True)
    references = p.add_mutually_exclusive_group()
    references.add_argument('--reference-adapter', type=Path, help='Optional fixed retention baseline; defaults to the source parent')
    references.add_argument('--reference-experiment', type=Path, help='Optional legacy Experiment 1 audited reference')
    p.add_argument('--reference-key', default='63', help='Audit key for the optional legacy reference; ignored otherwise')
    p.add_argument('--parent-id',default='final')
    p.add_argument('--write-scope', choices=('B','A+B'), default='B')
    args=p.parse_args()
    reference = None
    if args.reference_experiment is not None:
        reference = json.loads((args.reference_experiment/'request.json').read_text())['experiment_plan']['audited_norms'][args.reference_key]
    provenance=json.loads(args.provenance.read_text())
    result=export(args.source,args.work,args.destination,reference,provenance,parent_id=args.parent_id,write_scope=args.write_scope,reference_adapter=args.reference_adapter)
    print(json.dumps({k:v for k,v in result.items()if k!='module_update_norms'}))


if __name__=='__main__':main()
