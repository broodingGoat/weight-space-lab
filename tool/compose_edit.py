"""Compose a saved scalar control with a saved directional adapter edit."""
import argparse
import json
import re
from pathlib import Path

from .core import atomic_json, digest
from .edit_loop import apply_edit, validate_selector
from .evaluate import canonical
from .programmer_artifact import file_hash


def compose(original, half, directional, destination, reference_norms, *, parent_id='programmer-001'):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    original, half, directional, destination = [Path(x).resolve()for x in (original,half,directional,destination)]
    if destination.exists():raise ValueError('Use a new composition directory')
    half_manifest=json.loads((half/'edit-manifest.json').read_text())
    direction_manifest=json.loads((directional/'edit-manifest.json').read_text())
    original_hash=file_hash(original/'adapter_model.safetensors')
    manifests=(half_manifest,direction_manifest)
    for path,manifest in zip((half,directional),manifests):
        if file_hash(path/'adapter_model.safetensors')!=manifest['weight_sha256']:
            raise ValueError('Component adapter changed')
        if manifest['parent_weight_sha256']!=original_hash:
            raise ValueError('Both component edits must have the same original parent')
        if (path/'adapter_config.json').read_bytes()!=(original/'adapter_config.json').read_bytes():
            raise ValueError('Component configurations differ')
    scalar=half_manifest['spec']
    if scalar['operator']!='scale_lora_B':raise ValueError('The first component must be a saved B-scaling control')
    validate_selector(scalar['layers'],scalar['projections'])
    originals=load_file(original/'adapter_model.safetensors',device='cpu')
    scaled=load_file(half/'adapter_model.safetensors',device='cpu')
    parent=load_file(directional/'adapter_model.safetensors',device='cpu')
    if set(originals)!=set(parent)or set(originals)!=set(scaled):raise ValueError('Component tensor sets differ')
    def selected(name):
        match=re.search(r'\.layers\.(\d+)\.(?:self_attn|mlp)\.([^.]+)\.lora_B\.weight$',name)
        return bool(match and int(match[1])in scalar['layers']and match[2]in scalar['projections'])
    for name,value in originals.items():
        if any(t[name].dtype!=value.dtype or t[name].shape!=value.shape for t in (scaled,parent)):
            raise ValueError('Component shapes or dtypes differ')
        if '.lora_A.'in name and not torch.equal(parent[name],value):
            raise ValueError('This composition requires unchanged A tensors')
        expected=(value.float()*scalar['multiplier']).to(value.dtype)if selected(name)else value
        if not torch.equal(scaled[name],expected):raise ValueError('Saved scalar control differs from its specification')
    spec={'id':'half-plus-astra','operator':'scale_lora_B','parent':parent_id,
          'layers':scalar['layers'],'projections':scalar['projections'],'multiplier':scalar['multiplier'],
          'provenance':{'method':'composition','author':'user-requested local deterministic composition',
             'new_external_model_call':False,'scalar_component_sha256':half_manifest['weight_sha256'],
             'directional_component_sha256':direction_manifest['weight_sha256'],
             'formula':'B_combined = multiplier * B_directional on scalar-selected modules; B_directional elsewhere. A unchanged.',
             'components':[{'candidate_id':'scale-0p5','spec':scalar},{'candidate_id':parent_id,'spec':direction_manifest['spec']}],
             'scalar_control_included':True,'paper_replication_claim':False}}
    result=apply_edit(directional,destination,spec,reference_norms,direction_manifest['module_update_norms'])
    saved=load_file(destination/'adapter_model.safetensors',device='cpu')
    for name,value in parent.items():
        expected=(value.float()*scalar['multiplier']).to(value.dtype)if selected(name)else value
        if not torch.equal(saved[name],expected):raise RuntimeError('Composed tensor differs from the declared operation')
    changed_original=[name for name,value in originals.items()if not torch.equal(saved[name],value)]
    if any('.lora_A.'in name for name in changed_original):raise ValueError('This composition requires unchanged A tensors')
    result.update(source_weight_sha256=original_hash,source_unchanged=file_hash(original/'adapter_model.safetensors')==original_hash,
        component_sources_unchanged=all(file_hash(p/'adapter_model.safetensors')==m['weight_sha256']for p,m in zip((half,directional),manifests)),
        changed_tensor_count_from_original=len(changed_original),changed_tensors_from_original=changed_original,
        different_elements_from_original=sum(int((saved[name]!=originals[name]).sum())for name in changed_original),
        composition_validated=True,scope_note='Local composition of a scalar control with the saved Astra directional edit; no new external proposer call.')
    if not result['source_unchanged']or not result['component_sources_unchanged']:raise RuntimeError('An input artifact changed')
    result.pop('manifest_sha256',None);result['manifest_sha256']=digest(canonical(result))
    atomic_json(destination/'edit-manifest.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original','half','directional','destination','reference-experiment'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    norms=json.loads((args.reference_experiment/'request.json').read_text())['experiment_plan']['audited_norms']['63']
    result=compose(args.original,args.half,args.directional,args.destination,norms)
    print(json.dumps({k:result[k]for k in ('weight_sha256','fraction_of_adapter_retained','changed_tensor_count_from_original','different_elements_from_original','composition_validated')}))


if __name__=='__main__':main()
