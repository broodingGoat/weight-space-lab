"""Bounded programmed LoRA edits and deterministic greedy acceptance."""
import json
import math
import re
from pathlib import Path

from .core import atomic_json,digest
from .evaluate import canonical

PROJECTIONS=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
ATTENTION=PROJECTIONS[:4]
MLP=PROJECTIONS[4:]


def validate_selector(layers,projections):
    if not layers or len(set(layers))!=len(layers) or any(type(x)is not int or x<0 for x in layers):raise ValueError('Invalid layers')
    if not projections or len(set(projections))!=len(projections) or set(projections)-set(PROJECTIONS):raise ValueError('Invalid projection selector')


def accept(candidate,best,*,rule=None,pack=None):
    """Tuning improvement first; reject if check score regresses. Never read holdout."""
    if rule is not None:
        if pack is None:
            raise ValueError("Declared acceptance requires its frozen task pack")
        from weight_space_lab.acceptance import decide
        return decide(rule, candidate['metrics'], best['metrics'], pack)['accepted']
    return tuple(candidate['tuning'])>tuple(best['tuning']) and tuple(candidate['check'])>=tuple(best['check'])


def apply_edit(source,destination,spec,reference_norms,parent_norms,directions=None):
    import torch
    from safetensors.torch import load_file,save_file
    torch.set_num_threads(2)
    source,destination=Path(source).resolve(),Path(destination).resolve()
    if destination.exists() or source==destination or source in destination.parents or destination in source.parents:
        raise ValueError('Use a new separate artifact directory')
    layers=spec['layers'];projections=spec['projections'];validate_selector(layers,projections)
    operation=spec['operator']
    if operation not in ('scale_lora_B','project_lora_B'):raise ValueError('Unsupported edit')
    multiplier=spec.get('multiplier')
    if operation=='scale_lora_B' and (type(multiplier)not in(int,float) or not math.isfinite(multiplier) or not 0<=multiplier<=1):
        raise ValueError('Multiplier must be finite in [0,1]')
    config_bytes=(source/'adapter_config.json').read_bytes();config=json.loads(config_bytes)
    if config.get('peft_type')!='LORA' or config.get('bias','none')!='none' or any(config.get(k)for k in('use_dora','use_rslora','modules_to_save','rank_pattern','alpha_pattern')):
        raise ValueError('Ordinary uniform-rank LoRA required')
    before=digest((source/'adapter_model.safetensors').read_bytes())
    tensors=load_file(source/'adapter_model.safetensors',device='cpu');norms=dict(parent_norms)
    selected=[];changed=[];projection_residuals={}
    def hash_tensor(t):return digest(t.contiguous().view(torch.uint8).numpy().tobytes())
    original={k:hash_tensor(t)for k,t in tensors.items()}
    for key,tensor in list(tensors.items()):
        if not torch.isfinite(tensor).all():raise ValueError('Nonfinite tensor')
        m=re.search(r'\.layers\.(\d+)\.(?:self_attn|mlp)\.([^.]+)\.lora_B\.weight$',key)
        if not m or int(m[1])not in layers or m[2]not in projections:continue
        selected.append(key);module=key.removesuffix('.lora_B.weight')
        if operation=='scale_lora_B':
            edited=(tensor.float()*multiplier).to(tensor.dtype)
        else:
            u=directions[int(m[1])].double();length=u.norm().item()
            if not math.isfinite(length)or length<1e-12:raise ValueError('Invalid projection direction')
            u=u/length;b=tensor.double()
            edited=(b-u[:,None]*(u@b)[None,:]).to(tensor.dtype)
            projection_residuals[key]=float((u@edited.double()).norm()/(b.norm()+1e-30))
        tensors[key]=edited
        if hash_tensor(edited)!=original[key]:changed.append(key)
        # Reuse existing audit for all untouched modules; derive only edited norms.
        a=tensors[key.replace('.lora_B.weight','.lora_A.weight')].double();b=edited.double()
        scale=config['lora_alpha']/config['r']
        squared=(b.T@b*(a@a.T).T).sum().item()
        norms[module]=abs(scale)*math.sqrt(max(0.,squared))
    expected=len(layers)*len(projections)
    if len(selected)!=expected:raise ValueError(f'Selector expected {expected} modules; found {len(selected)}')
    destination.mkdir(parents=True)
    save_file(tensors,destination/'adapter_model.safetensors',metadata={'format':'pt'})
    (destination/'adapter_config.json').write_bytes(config_bytes)
    reloaded=load_file(destination/'adapter_model.safetensors',device='cpu')
    for k,t in reloaded.items():
        if not torch.equal(t,tensors[k]):raise RuntimeError('Reload mismatch')
        if k not in selected and hash_tensor(t)!=original[k]:raise RuntimeError('Unselected tensor changed')
    if digest((source/'adapter_model.safetensors').read_bytes())!=before:raise RuntimeError('Parent weights changed')
    energy=sum(n*n for n in norms.values());denom=sum(n*n for n in reference_norms.values())
    report={'schema_version':1,'category':'programmed_edit','spec':spec,'parent_weight_sha256':before,
        'weight_sha256':digest((destination/'adapter_model.safetensors').read_bytes()),'config_sha256':digest(config_bytes),
        'selected_tensors':selected,'changed_tensors':changed,'selected_tensor_count':len(selected),'changed_tensor_count':len(changed),
        'module_update_norms':norms,'fraction_of_adapter_retained':energy/denom,
        'retention_metric':'Sum of squared effective BA update Frobenius norms divided by original final-adapter value; magnitude, not capability retention.',
        'nonzero_module_fraction':sum(n>0 for n in norms.values())/len(norms),
        'projection_residuals':projection_residuals,'source_unchanged':True,'unselected_tensors_unchanged':True,
        'base_weights_modified':False,'gradient_fitting_performed':False}
    report['manifest_sha256']=digest(canonical(report));atomic_json(destination/'edit-manifest.json',report)
    return report


def propose_next(stage,best_id,*,schedule=None):
    """Finite declared proposals; candidate order is fixed, acceptance is greedy."""
    if schedule is not None:
        return scheduled_proposals(schedule, best_id, stage=stage)
    layers=list(range(18,24))
    if stage=='strength':
        return [{'id':f'scale-{str(v).replace(".","p")}','parent':'final','operator':'scale_lora_B','layers':layers,'projections':list(PROJECTIONS),'multiplier':v}for v in(.5,.25,0.)]
    if stage=='scope':
        return [{'id':name+'-off','parent':best_id,'operator':'scale_lora_B','layers':layers,'projections':list(projections),'multiplier':0.}for name,projections in(('attention',ATTENTION),('mlp',MLP))]
    if stage=='single':
        return [{'id':f'layer-{layer}-off','parent':best_id,'operator':'scale_lora_B','layers':[layer],'projections':list(PROJECTIONS),'multiplier':0.}for layer in layers]
    if stage=='projection':
        return [{'id':'project-'+name,'parent':best_id,'operator':'project_lora_B','layers':layers,'projections':['down_proj'],'direction':name}for name in('activation_delta','logit_gap_gradient')]
    raise ValueError('Unknown stage')


def validate_schedule(schedule):
    """Validate explicit targets; no layer range is inferred for new experiments."""
    validate_selector(schedule['layers'], schedule['projections'])
    multipliers = schedule['multipliers']
    if not isinstance(multipliers, list) or not multipliers or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in multipliers):
        raise ValueError('Schedule multipliers must be finite values in [0,1]')
    if schedule.get('grouping') not in ('all', 'layer', 'projection', 'attention_mlp'):
        raise ValueError('Declare all, layer, projection or attention_mlp grouping')
    count = len(schedule['layers']) if schedule['grouping'] == 'layer' else len(schedule['projections']) if schedule['grouping'] == 'projection' else 2 if schedule['grouping'] == 'attention_mlp' else 1
    if type(schedule.get('max_candidates')) is not int or schedule['max_candidates'] < count * len(multipliers):
        raise ValueError('Schedule needs a sufficient explicit max_candidates limit')


def scheduled_proposals(schedule, parent, *, stage=None):
    """Expand a finite content-defined selector schedule, including non-Qwen depths."""
    validate_schedule(schedule)
    layers, projections = schedule['layers'], schedule['projections']
    grouping = schedule['grouping']
    groups = [(layers, projections)]
    if grouping == 'layer':
        groups = [([layer], projections) for layer in layers]
    elif grouping == 'projection':
        groups = [(layers, [projection]) for projection in projections]
    elif grouping == 'attention_mlp':
        groups = [(layers, [p for p in projections if p in scope]) for scope in (ATTENTION, MLP)]
        groups = [(ls, ps) for ls, ps in groups if ps]
    return [{'id': f'schedule-{index:03d}', 'parent': parent, 'operator': 'scale_lora_B',
             'layers': ls, 'projections': ps, 'multiplier': multiplier}
            for index, (ls, ps, multiplier) in enumerate(
                (ls, ps, multiplier) for ls, ps in groups for multiplier in schedule['multipliers'])]
