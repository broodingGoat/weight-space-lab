"""Finite local weight-edit loop. Python edits; Qwen generates; isolated CPU scorer grades."""
import argparse
import gc
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .core import atomic_json,build_prompt,digest,response_metrics
from .evaluate import canonical
from .edit_loop import apply_edit,accept,propose_next,PROJECTIONS
from .worker import fingerprint,generation_options


class Harness:
    def __init__(self,request,progress):
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
        from peft import PeftModel
        self.torch=torch;self.request=request;self.plan=request['experiment_plan'];self.config=request['config'];self.progress=progress
        self.base_path=Path(self.config['models']['base']['path'])
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA/BF16 required')
        self.source=fingerprint(self.base_path,progress)
        if self.source['content_sha256']!=self.plan['expected_base_content_sha256']:raise ValueError('Base source changed')
        self.tokenizer=AutoTokenizer.from_pretrained(self.base_path,local_files_only=True,trust_remote_code=False)
        self.options=generation_options(self.config,self.tokenizer)
        self.versions={n:importlib.metadata.version(n)for n in('torch','transformers','accelerate','bitsandbytes','safetensors','peft')}
        self.inputs={}
        for task in self.plan['tasks']:
            rendered=self.tokenizer.apply_chat_template([{'role':'user','content':build_prompt(task['task'])}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=self.tokenizer(rendered,return_tensors='pt',add_special_tokens=False)
            self.inputs[task['id']]=(rendered,ids)
        progress('Loading the pinned base once in NF4/BF16')
        started=time.monotonic()
        base=AutoModelForCausalLM.from_pretrained(self.base_path,local_files_only=True,trust_remote_code=False,
            torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        self.model=PeftModel.from_pretrained(base,self.plan['original_adapter_path'],adapter_name='active',is_trainable=False,local_files_only=True).eval()
        self.model.requires_grad_(False);self.load_seconds=time.monotonic()-started;self.loaded=Path(self.plan['original_adapter_path']).resolve()

    def load(self,path):
        path=Path(path).resolve()
        if path!=self.loaded:
            self.model.delete_adapter('active')
            self.model.load_adapter(str(path),adapter_name='active',is_trainable=False,local_files_only=True)
            self.model.set_adapter('active');self.model.requires_grad_(False);self.model.eval();self.loaded=path

    def run(self,variant,path,runs,parent_id,*,intervention=None):
        from transformers import set_seed
        from contextlib import nullcontext
        if path:self.load(path)
        adapter_source=fingerprint(Path(path),self.progress,adapter=True) if path else None
        cells=[]
        context=nullcontext() if path else self.model.disable_adapter()
        with context:
            for task in self.plan['tasks']:
                self.progress('Generating '+variant+' · '+task['id'])
                rendered,cpu_inputs=self.inputs[task['id']];inputs=cpu_inputs.to('cuda')
                ids=inputs['input_ids'][0].tolist()
                set_seed(self.config['generation'].get('seed',42));start=time.monotonic()
                with self.torch.inference_mode():generated=self.model.generate(**inputs,**self.options)
                self.torch.cuda.synchronize();elapsed=time.monotonic()-start
                tokens=generated[0,len(ids):].tolist();raw=self.tokenizer.decode(tokens,skip_special_tokens=True)
                run_id=uuid.uuid4().hex;directory=runs/run_id;directory.mkdir();role='adapter' if path else 'base'
                result={'role':role,'model_name':variant,'source':self.source,'adapter_source':adapter_source,'raw_response':raw,
                    'generated_token_ids':tokens,'input_token_ids':ids,'rendered_prompt':rendered,'rendered_prompt_sha256':digest(rendered.encode()),
                    'generation_profile_verified':True,'generation_config':self.options['generation_config'].to_dict(),'use_model_defaults':False,
                    'tokenizer_source':'base','tokenizer_sha256':digest((self.base_path/'tokenizer.json').read_bytes()),'own_tokenizer_matches_base':True,
                    'input_tokens':len(ids),'output_tokens':len(tokens),'termination':'eos' if tokens and tokens[-1]==self.tokenizer.eos_token_id else 'output_limit',
                    'load_seconds':round(self.load_seconds,3),'generation_seconds':round(elapsed,3),'peak_allocated_vram_bytes':self.torch.cuda.max_memory_allocated(),
                    'gpu':self.torch.cuda.get_device_name(0),'versions':self.versions,'python':platform.python_version(),'metrics':response_metrics(raw,tokens),
                    'experiment_variant':variant,'task_id':task['id']}
                if intervention is not None:
                    result['transient_intervention']=intervention
                cell_config=json.loads(json.dumps(self.config))
                if path:cell_config['models']['adapter']={'path':str(self.base_path),'adapter_path':str(path),'name':variant}
                atomic_json(directory/'request.json',{'schema_version':1,'kind':'development-cell','task':task['task'],'config':cell_config,
                    'execution_roles':[role],'task_id':task['id'],'experiment_variant':variant,'experiment_parent_id':parent_id,
                    **({'transient_intervention':intervention}if intervention is not None else {})})
                atomic_json(directory/(role+'.json'),result)
                atomic_json(directory/'run.json',{'id':run_id,'kind':'development-cell','title':variant+' · '+task['id'],
                    'status':'complete','created_at':time.time(),'finished_at':time.time(),'error':None})
                cells.append({'variant':variant,'task_id':task['id'],'run_id':run_id,'role':role,'response_path':str(directory/(role+'.json')),
                              'termination':result['termination'],'output_tokens':len(tokens)})
        return cells

    def directions(self,output):
        """Mean prompt-final down_proj output difference and local logit-gap gradient, tuning only."""
        import torch
        from safetensors.torch import save_file
        self.load(self.plan['original_adapter_path']);layers=self.plan['edit_layers'];vectors={};acc={k:{l:[]for l in layers}for k in('activation_delta','logit_gap_gradient')}
        impl=self.tokenizer.encode('Implementation',add_special_tokens=False);deff=self.tokenizer.encode('def',add_special_tokens=False)
        if len(impl)!=1 or len(deff)!=1:raise ValueError('Logit-gap strings must each map to one exact token')
        modules={l:self.model.get_base_model().model.layers[l].mlp.down_proj for l in layers}
        def forward(inputs,gradient=False):
            captures={};handles=[]
            for layer,module in modules.items():
                def hook(_,args,out,layer=layer):captures[layer]=out if gradient else out[0,-1].detach().float().cpu()
                handles.append(module.register_forward_hook(hook))
            try:
                if gradient:
                    embeds=self.model.get_input_embeddings()(inputs['input_ids']).detach().requires_grad_(True)
                    result=self.model(inputs_embeds=embeds,attention_mask=inputs['attention_mask'],use_cache=False)
                    gap=result.logits[0,-1,impl[0]].float()-result.logits[0,-1,deff[0]].float()
                    grads=torch.autograd.grad(gap,[captures[l]for l in layers])
                    return {l:g[0,-1].detach().float().cpu()for l,g in zip(layers,grads)}
                with torch.inference_mode():self.model(**inputs,use_cache=False)
                return captures
            finally:
                for handle in handles:handle.remove()
        for task in self.plan['tasks'][:6]:
            self.progress('Capturing two projection directions · tuning '+task['id'])
            inputs=self.inputs[task['id']][1].to('cuda')
            with self.model.disable_adapter():base=forward(inputs)
            adapter=forward(inputs);gradient=forward(inputs,gradient=True)
            for l in layers:
                acc['activation_delta'][l].append(adapter[l]-base[l]);acc['logit_gap_gradient'][l].append(gradient[l])
        for kind,values in acc.items():
            for layer,items in values.items():
                vector=torch.stack(items).mean(0)
                if not torch.isfinite(vector).all()or vector.norm()<1e-12:raise ValueError('Degenerate measured direction')
                vectors[f'{kind}.{layer}']=vector.contiguous()
        save_file(vectors,output)
        return {kind:{l:vectors[f'{kind}.{l}']for l in layers}for kind in acc}, {'path':str(output),'sha256':digest(output.read_bytes()),
            'tuning_task_ids':[t['id']for t in self.plan['tasks'][:6]],'implementation_token_id':impl[0],'def_token_id':deff[0],
            'position':'last input token at assistant prefix; no supplied answer tokens',
            'activation_direction':'Mean(original adapter down_proj output minus base output), separately per layer.',
            'logit_direction':'Mean local gradient of Implementation-minus-def logit gap with respect to each down_proj output. Not raw unembedding rows.',
            'norms':{k:float(v.norm())for k,v in vectors.items()}}


def generate(request,output,progress_path):
    import torch
    torch.set_num_threads(2)
    plan=request['experiment_plan'];directory=output.parent;runs=directory.parent;artifacts=Path(plan['artifacts_dir']);artifacts.mkdir(parents=True,exist_ok=True)
    def progress(message):atomic_json(progress_path,{'role':'adapter','message':message});print(message,flush=True)
    report={'schema_version':1,'status':'running','category':'programmed_edit_loop','cells':[],'ledger':[],'controls':{},'best_candidate_id':None,
            'tuning_ids':[t['id']for t in plan['tasks'][:6]],'check_ids':[t['id']for t in plan['tasks'][6:]],'holdout_used':False,'privacy_retention':'unverified'}
    if output.exists():
        saved=json.loads(output.read_text())
        if saved.get('ledger'):report=saved;report['status']='running'
    atomic_json(output,report)
    original=Path(plan['original_adapter_path']);original_hash=digest((original/'adapter_model.safetensors').read_bytes())
    if original_hash!=digest((original/'checkpoint-63/adapter_model.safetensors').read_bytes()):raise ValueError('Final/63 audit alias no longer valid')
    reference_norms=plan['audited_norms']['63'];denom=sum(n*n for n in reference_norms.values())
    harness=Harness(request,progress);cache={};by_id={};best=None
    for entry in report['ledger']:
        path=Path(entry['adapter_path'])if entry['adapter_path']else None
        if path:
            if digest((path/'adapter_model.safetensors').read_bytes())!=entry['weight_sha256']:raise ValueError('Saved candidate changed')
            metric=json.loads((path/'edit-manifest.json').read_text());norms=metric['module_update_norms']
        else:norms={}
        by_id[entry['candidate_id']]={'entry':entry,'norms':norms,'path':path}
        key='base'if path is None else digest(canonical({'weights':entry['weight_sha256'],'config':digest((path/'adapter_config.json').read_bytes())}))
        cache[key]={'candidate_id':entry['candidate_id'],'cells':entry['cells'],'summary':{k:entry[k]for k in('tuning','check')}}
        if entry['accepted']:best=entry
    def persist(entry):
        report['ledger'].append(entry);report['best_candidate_id']=best['candidate_id'] if best else None
        report['best_adapter_path']=best['adapter_path'] if best else None
        report['interpretation']='Running the finite edit search; functional/strict counts are separate. Privacy retention unverified.'
        atomic_json(output,report)
        with (directory/'ledger.jsonl').open('a')as stream:stream.write(json.dumps(entry,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
        print('TABLE '+json.dumps({k:entry.get(k)for k in('stage','candidate_id','category','tuning','check','fraction_of_adapter_retained','accepted','reused_from')}),flush=True)
    def evaluate(candidate_id,path,stage,category,metrics,spec=None,select=True):
        nonlocal best
        if candidate_id in by_id:return by_id[candidate_id]['entry']
        key='base' if path is None else digest(canonical({'weights':digest((path/'adapter_model.safetensors').read_bytes()),'config':digest((path/'adapter_config.json').read_bytes())}))
        reused=cache.get(key)
        if reused:
            cells=[{**c,'variant':candidate_id,'reused_from_run_id':c['run_id']}for c in reused['cells']]
            summary=dict(reused['summary'])
        else:
            cells=harness.run(candidate_id,path,runs,directory.name)
            score_request=directory/(candidate_id+'-score-request.json');score_output=directory/(candidate_id+'-scores.json')
            atomic_json(score_request,{'manifest':plan['manifest_path'],'cells':cells})
            progress('Scoring '+candidate_id+' in isolated CPU subprocess')
            subprocess.run([sys.executable,'-m','tool.loop_score','--request',str(score_request),'--output',str(score_output)],check=True)
            scored=json.loads(score_output.read_text())
            for cell,result in zip(cells,scored['cells']):cell['score']={k:result['score'][k]for k in('strict_pass','lenient_pass','test_sha256')}
            tuning=cells[:6];check=cells[6:]
            summary={'tuning':[sum(c['score'][k]for c in tuning)for k in('lenient_pass','strict_pass')],
                     'check':[sum(c['score'][k]for c in check)for k in('lenient_pass','strict_pass')]}
            cache[key]={'candidate_id':candidate_id,'cells':cells,'summary':summary}
        entry={'candidate_id':candidate_id,'stage':stage,'category':category,'adapter_path':str(path)if path else None,
            'weight_sha256':digest((path/'adapter_model.safetensors').read_bytes())if path else None,
            'fraction_of_adapter_retained':metrics['fraction_of_adapter_retained'],'nonzero_module_fraction':metrics.get('nonzero_module_fraction'),
            'spec':spec,'cells':cells,**summary,'accepted':False,'reused_from':reused['candidate_id']if reused else None}
        by_id[candidate_id]={'entry':entry,'norms':metrics['module_update_norms'],'path':path}
        if select and category!='base_anchor' and (best is None or accept(entry,best)):
            entry['accepted']=True;best=entry
        report['cells'].extend(cells);persist(entry);return entry
    # 1: checkpoints, keeping rollback outcomes separate from programmed edits.
    evaluate('base',None,'1-checkpoints','base_anchor',{'fraction_of_adapter_retained':0.,'module_update_norms':{}},select=False)
    for step in('21','42','63','final'):
        src=original/('checkpoint-'+step)if step!='final' else original
        candidate_id='final'if step=='final'else 'checkpoint-'+step
        if candidate_id in by_id:continue
        path=artifacts/('checkpoint-'+step);path.mkdir(exist_ok=True)
        for name in('adapter_config.json','adapter_model.safetensors'):shutil.copy2(src/name,path/name)
        norms=plan['audited_norms']['63'if step=='final'else step]
        metric={'module_update_norms':norms,'fraction_of_adapter_retained':sum(n*n for n in norms.values())/denom,'nonzero_module_fraction':sum(n>0 for n in norms.values())/len(norms)}
        atomic_json(path/'edit-manifest.json',{'category':'checkpoint_rollback','source':str(src),'weight_sha256':digest((path/'adapter_model.safetensors').read_bytes()),**metric})
        evaluate('final'if step=='final'else 'checkpoint-'+step,path,'1-checkpoints','checkpoint_rollback',metric)
    # 2: fixed strengths, including the previously saved zero-update hypothesis.
    def edited(spec,stage,directions=None):
        if spec['id']in by_id:return by_id[spec['id']]['entry']
        parent=by_id[spec['parent']];path=artifacts/spec['id']
        if path.exists():
            metric=json.loads((path/'edit-manifest.json').read_text())
            if metric['spec']!=spec or digest((path/'adapter_model.safetensors').read_bytes())!=metric['weight_sha256']:raise ValueError('Partial candidate identity mismatch')
        else:metric=apply_edit(parent['path'],path,spec,reference_norms,parent['norms'],directions)
        return evaluate(spec['id'],path,stage,'programmed_edit',metric,spec)
    for spec in propose_next('strength',best['candidate_id']):edited(spec,'2-strength')
    # 3: fair scope pair, then greedy sequential single-layer proposals.
    report.setdefault('scope_parent_id',best['candidate_id']);atomic_json(output,report)
    for spec in propose_next('scope',report['scope_parent_id']):edited(spec,'3-scope')
    for layer in range(18,24):
        spec=next(s for s in propose_next('single',best['candidate_id'])if s['layers']==[layer]);edited(spec,'3-single-layer')
    # 4: separately measured direction-removal candidates, same frozen parent.
    directions,provenance=harness.directions(artifacts/'directions.safetensors');report['direction_provenance']=provenance;atomic_json(output,report)
    report.setdefault('projection_parent_id',best['candidate_id']);atomic_json(output,report)
    for spec in propose_next('projection',report['projection_parent_id']):edited(spec,'4-direction-projection',directions[spec['direction']])
    # 5: export winner and prove a fresh Python/model process reproduces token IDs.
    winning=artifacts/'best-adapter';winning.mkdir(exist_ok=True)
    for name in('adapter_config.json','adapter_model.safetensors','edit-manifest.json'):shutil.copy2(Path(best['adapter_path'])/name,winning/name)
    expected={c['task_id']:json.loads(Path(c['response_path']).read_text())['generated_token_ids']for c in best['cells']}
    del harness;gc.collect();torch.cuda.empty_cache()
    verify_request=directory/'fresh-request.json';verify_output=directory/'fresh-verification.json'
    atomic_json(verify_request,{'request':request,'adapter_path':str(winning),'parent_id':directory.name,'expected':expected,'runs':str(runs)})
    lock_fds=[]
    for name in os.listdir('/proc/self/fd'):
        try:
            if os.readlink('/proc/self/fd/'+name).endswith(f'weight-space-lab-gpu-{os.getuid()}.lock'):lock_fds.append(int(name))
        except OSError:pass
    progress('Fresh-process verification of the saved best adapter')
    subprocess.run([sys.executable,'-m','tool.edit_experiment_worker','--verify-request',str(verify_request),'--output',str(verify_output)],check=True,pass_fds=tuple(lock_fds))
    verification=json.loads(verify_output.read_text());report['fresh_verification']=verification;report['cells'].extend(verification['cells'])
    report['controls']={'fresh_process_reproduces_all_12_tasks':verification['passed'],
        'original_weights_unchanged':digest((original/'adapter_model.safetensors').read_bytes())==original_hash,
        'final_equals_checkpoint_63_weights':original_hash==digest((original/'checkpoint-63/adapter_model.safetensors').read_bytes())}
    report['best_adapter_path']=str(winning);report['status']='complete'if all(report['controls'].values())else'failed_controls'
    report['interpretation']=f"Best {best['candidate_id']}: tuning function/strict {best['tuning']}/6; check function/strict {best['check']}/6. Checkpoints are rollback baselines, not programmed-edit successes. Privacy retention unverified."
    atomic_json(output,report)
    if report['status']!='complete':raise RuntimeError('Final controls failed')
    progress('Edit loop complete; ledger and best adapter saved')


def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-request',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    q=json.loads(args.verify_request.read_text());h=Harness(q['request'],lambda m:print(m,flush=True))
    cells=h.run('fresh-best',Path(q['adapter_path']),Path(q['runs']),q['parent_id']);matches={}
    for c in cells:matches[c['task_id']]=json.loads(Path(c['response_path']).read_text())['generated_token_ids']==q['expected'][c['task_id']]
    atomic_json(args.output,{'passed':all(matches.values()),'matches':matches,'cells':cells,'adapter_weight_sha256':digest((Path(q['adapter_path'])/'adapter_model.safetensors').read_bytes())})
    if not all(matches.values()):raise SystemExit(1)


if __name__=='__main__':main()
