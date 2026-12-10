"""Persistent, separately saved ordinary-LoRA tensor edits. Never overwrite source."""
import argparse
import json
import re
from pathlib import Path

from .core import atomic_json, digest
from .evaluate import canonical


def create(source, destination, specification):
    import torch
    from safetensors.torch import load_file, save_file
    torch.set_num_threads(2)
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or source in destination.parents or destination in source.parents:
        raise ValueError('Source and destination must be separate directories')
    if destination.exists(): raise ValueError('Destination must not exist; artifacts are immutable')
    spec = dict(specification)
    if (spec.get('schema_version') != 1 or spec.get('operator') != 'zero_lora_B'
            or spec.get('category') != 'programmed_edit' or spec.get('modules') != 'all'
            or spec.get('fit_parameters') is not False):
        raise ValueError('Only the declared programmed zero_lora_B operator is supported')
    layers = spec.get('layers')
    if not isinstance(layers,list) or not layers or any(type(x) is not int or x < 0 for x in layers) or len(layers)!=len(set(layers)):
        raise ValueError('Select unique nonnegative layer indices')
    config_bytes = (source/'adapter_config.json').read_bytes()
    config = json.loads(config_bytes)
    if (config.get('peft_type')!='LORA' or config.get('bias','none')!='none' or
            any(config.get(k) for k in ('use_dora','use_rslora','modules_to_save','rank_pattern','alpha_pattern'))):
        raise ValueError('Only ordinary LoRA without additional trained modules/biases is supported')
    weight_path = source/'adapter_model.safetensors'
    source_hash = digest(weight_path.read_bytes())
    weights = load_file(weight_path,device='cpu')
    if any(not torch.isfinite(t).all().item() for t in weights.values()): raise ValueError('Nonfinite original tensor')
    def tensor_hash(t): return digest(t.contiguous().view(torch.uint8).numpy().tobytes())
    original_hashes = {k:tensor_hash(t) for k,t in weights.items()}
    selected=[]
    for key in weights:
        match=re.search(r'\.layers\.(\d+)\.',key)
        if not match or not key.endswith(('.lora_A.weight','.lora_B.weight')):
            raise ValueError('Unexpected adapter tensor: '+key)
        if int(match[1]) in layers and key.endswith('.lora_B.weight'):
            if key.replace('.lora_B.weight','.lora_A.weight') not in weights: raise ValueError('Missing A partner')
            selected.append(key)
    found={int(re.search(r'\.layers\.(\d+)\.',k)[1]) for k in selected}
    if found != set(layers): raise ValueError('Some selected layers have no adapter tensors')
    changed_elements=0; squared_delta=0.; total_squared=0.
    for key,t in weights.items():
        total_squared+=t.double().square().sum().item()
        if key in selected:
            changed_elements+=torch.count_nonzero(t).item()
            squared_delta+=t.double().square().sum().item()
            weights[key]=torch.zeros_like(t)
    destination.mkdir(parents=True)
    save_file(weights,destination/'adapter_model.safetensors',metadata={'format':'pt'})
    (destination/'adapter_config.json').write_bytes(config_bytes)
    reloaded=load_file(destination/'adapter_model.safetensors',device='cpu')
    for key,t in reloaded.items():
        if key in selected:
            if torch.count_nonzero(t).item()!=0: raise RuntimeError('Edit failed to persist')
        elif tensor_hash(t)!=original_hashes[key]: raise RuntimeError('Unselected tensor changed')
        if not torch.equal(t,weights[key]): raise RuntimeError('Reloaded tensor differs')
    if digest(weight_path.read_bytes())!=source_hash or (source/'adapter_config.json').read_bytes()!=config_bytes:
        raise RuntimeError('Original adapter changed during editing')
    report={'schema_version':1,'category':'programmed_edit','operator':'zero_lora_B',
            'specification':spec,'source_weight_sha256':source_hash,'source_config_sha256':digest(config_bytes),
            'edited_weight_sha256':digest((destination/'adapter_model.safetensors').read_bytes()),
            'edited_config_sha256':digest((destination/'adapter_config.json').read_bytes()),
            'selected_tensors':sorted(selected),'selected_tensor_count':len(selected),'total_tensor_count':len(weights),
            'changed_nonzero_elements':changed_elements,'total_adapter_elements':sum(t.numel() for t in weights.values()),
            'adapter_parameter_delta_l2':squared_delta**.5,
            'adapter_parameter_relative_delta_l2':(squared_delta/total_squared)**.5 if total_squared else 0.,
            'metric_scope':'Stored adapter parameters; not the effective dense BA update norm.',
            'unselected_tensors_bitwise_unchanged':True,'source_files_unchanged':True,'reload_verified':True,
            'base_weights_modified':False,'gradient_fitting_performed':False}
    report['manifest_sha256']=digest(canonical(report))
    atomic_json(destination/'edit-manifest.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--spec',type=Path,default=Path('examples/edits/zero-layers-18-23.json'))
    args=parser.parse_args()
    print(json.dumps(create(args.source,args.output,json.loads(args.spec.read_text())),indent=2))


if __name__=='__main__':main()
