# -*- coding: utf-8 -*-
#!/usr/bin/env python
"""Single-device Muon/AdamW QA runner. No work occurs on import.
Muon adapted from KellerJordan/Muon commit f98f1cacc0263b04290753e32be8d498c1efc806.
MIT attribution and upstream license are in references/.
"""
import argparse, contextlib, csv, importlib.util, json, math, os, platform, random
import statistics, sys, time, urllib.request, zipfile, gc, subprocess
from pathlib import Path
from datetime import datetime, timezone, timedelta
ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path(os.environ.get("MUON_SOURCE_ROOT", str(ROOT.parent / "2026_10_Muon知识QA优化大作业"))).resolve()
LABELS = ('A','B','C','D')
DATA_URL = 'https://s3-us-west-2.amazonaws.com/ai2-website/data/OpenBookQA-V1-Sep2018.zip'
EXPECTED = {'train':4957,'validation':500,'test':500}
MODEL_ID = 'HuggingFaceTB/SmolLM2-135M'
MUON_COMMIT = 'f98f1cacc0263b04290753e32be8d498c1efc806'
def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
def path_for(split):
    return SOURCE_ROOT/'data'/('2026_10_'+split+'.jsonl')
def read_rows(split,limit=None):
    path=path_for(split)
    if not path.exists(): raise FileNotFoundError('Run data first: '+str(path))
    rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    return rows[:limit] if limit is not None else rows
def normalize(row):
    choices=row['question']['choices']; mapping={c['label']:c['text'] for c in choices}
    if len(choices)!=4 or set(mapping)!=set(LABELS) or row['answerKey'] not in LABELS:
        raise ValueError('Invalid choices/answer: '+row['id'])
    return dict(id=row['id'],question=row['question']['stem'],choices=mapping,answer_label=row['answerKey'])
def prompt(row):
    return 'Question: '+row['question']+'\n'+'\n'.join(k+'. '+row['choices'][k] for k in LABELS)+'\nAnswer:'
def audit_data():
    ids,texts,dups,repeated,counts={},{},[],[],{}
    full_prompts,exact_duplicates={},[]
    for split in EXPECTED:
        rows=read_rows(split); local=set(); labels={k:0 for k in LABELS}
        if len(rows)!=EXPECTED[split]: raise ValueError('Unexpected count: '+split)
        for row in rows:
            if row['id'] in local: raise ValueError('Duplicate id within '+split)
            local.add(row['id'])
            if set(row)!=set(['id','question','choices','answer_label']): raise ValueError('Unexpected fields')
            if set(row['choices'])!=set(LABELS) or row['answer_label'] not in LABELS: raise ValueError('Invalid row')
            labels[row['answer_label']]+=1
            full_key=' '.join(prompt(row).split())
            if full_key in full_prompts: exact_duplicates.append(dict(first=full_prompts[full_key],second=dict(split=split,id=row['id'])))
            else: full_prompts[full_key]=dict(split=split,id=row['id'])
            if row['id'] in ids: dups.append(dict(id=row['id'],splits=[ids[row['id']],split]))
            ids[row['id']]=split
            key=' '.join(row['question'].casefold().split())
            if key in texts: repeated.append(dict(first=texts[key],second=dict(split=split,id=row['id'])))
            else: texts[key]=dict(split=split,id=row['id'])
        counts[split]=dict(count=len(rows),label_counts=labels)
    report=dict(recorded_at=now(),counts=counts,cross_split_duplicate_ids=dups,
                duplicate_question_text=repeated,duplicate_full_prompt=exact_duplicates,
                cross_split_repeated_stems=sum(x['first']['split']!=x['second']['split'] for x in repeated),
                cross_split_exact_prompt_duplicates=sum(x['first']['split']!=x['second']['split'] for x in exact_duplicates),policy='Report only; no silent deletion or reshuffling')
    dump(ROOT/'data/2026_10_\u6570\u636e\u5ba1\u8ba1.json',report)
    print('Counts:',{k:v['count'] for k,v in counts.items()},'Cross-split duplicate IDs:',len(dups),'Repeated stems:',len(repeated))
    return report
def prepare_data():
    raw=ROOT/'data/raw'; raw.mkdir(parents=True,exist_ok=True)
    archive=raw/'OpenBookQA-V1-Sep2018.zip'
    if not archive.exists():
        req=urllib.request.Request(DATA_URL,headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req,timeout=90) as response: content=response.read()
        if not content.startswith(b'PK'): raise ValueError('Not a ZIP response')
        archive.write_bytes(content)
    with zipfile.ZipFile(archive) as z:
        for split,name in [('train','train.jsonl'),('validation','dev.jsonl'),('test','test.jsonl')]:
            names=[n for n in z.namelist() if n.endswith('/Data/Main/'+name)]
            if len(names)!=1: raise ValueError('Cannot locate '+name)
            content=z.read(names[0]); rows=[normalize(json.loads(x)) for x in content.decode('utf-8-sig').splitlines() if x.strip()]
            if len(rows)!=EXPECTED[split]: raise ValueError('Unexpected data count')
            for dst,data in [(raw/name,content),(path_for(split),''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows).encode('utf-8'))]:
                if dst.exists() and dst.read_bytes()!=data: raise ValueError('Refusing to overwrite changed file: '+str(dst))
                dst.write_bytes(data)
    dump(ROOT/'data/2026_10_\u6570\u636e\u53d6\u5f97\u8bb0\u5f55.json',dict(recorded_at=now(),official_release_url=DATA_URL,
        archive_bytes=archive.stat().st_size,main_split_counts=EXPECTED,facts_or_retrieval_used=False,qa_training_run=False))
    audit_data()
def doctor():
    info=dict(python=sys.executable,python_version=platform.python_version(),project_root=str(ROOT),
              packages={k:bool(importlib.util.find_spec(k)) for k in ['torch','transformers','huggingface_hub','safetensors','matplotlib']})
    if info['packages']['torch']:
        import torch
        info.update(torch_version=torch.__version__,cuda_available=torch.cuda.is_available(),cuda_runtime=torch.version.cuda)
        if torch.cuda.is_available(): info.update(gpu=torch.cuda.get_device_name(0),bf16_supported=torch.cuda.is_bf16_supported())
    print(json.dumps(info,ensure_ascii=False,indent=2)); return info
def download_model():
    from huggingface_hub import HfApi,snapshot_download
    version_file=SOURCE_ROOT/'models/2026_10_\u6a21\u578b\u7248\u672c.json'
    old=read_json(version_file) if version_file.exists() else None
    if old and old.get('status')=='downloaded' and old.get('source')=='ModelScope mirror':
        import hashlib
        folder=SOURCE_ROOT/'models/SmolLM2-135M'
        for item in old['files']:
            local=folder/item['path']
            if not local.exists() or local.stat().st_size!=item['bytes']:
                raise ValueError('Local model file missing or incomplete: '+str(local))
            if hashlib.sha256(local.read_bytes()).hexdigest()!=item['sha256']:
                raise ValueError('Local model file failed checksum: '+str(local))
        print('Verified existing local ModelScope snapshot; no download required.')
        return
    revision=old['revision'] if old else HfApi().model_info(MODEL_ID).sha
    dest=SOURCE_ROOT/'models/SmolLM2-135M'
    dump(version_file,dict(recorded_at=now(),model_id=MODEL_ID,revision=revision,status='downloading',local_path='models/SmolLM2-135M'))
    dest.mkdir(parents=True,exist_ok=True)
    snapshot_download(repo_id=MODEL_ID,revision=revision,local_dir=str(dest),
        allow_patterns=['*.json','*.safetensors','*.model','*.txt','tokenizer*'])
    if not list(dest.glob('*.safetensors')): raise ValueError('No safetensors weights downloaded')
    dump(ROOT/'models/2026_10_\u6a21\u578b\u7248\u672c.json',dict(recorded_at=now(),model_id=MODEL_ID,revision=revision,local_path='models/SmolLM2-135M',status='downloaded'))
    print('Downloaded fixed model revision:',revision)
def seed_all(seed):
    import torch
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
def encode(row,tokenizer,max_length):
    prefix=tokenizer.encode(prompt(row),add_special_tokens=False)
    candidates=[tokenizer.encode(' '+x,add_special_tokens=False) for x in LABELS]
    if not prefix or any(not x for x in candidates): raise ValueError('Empty encoding')
    if any(len(prefix)+len(x)>max_length for x in candidates):
        raise ValueError('Overlength item '+row['id']+'; increase --max-length consistently; no silent truncation')
    return dict(id=row['id'],prefix=prefix,candidates=candidates,gold=LABELS.index(row['answer_label']))
def sequence(row,candidate):
    suffix=row['candidates'][candidate]
    return row['prefix']+suffix,[-100]*len(row['prefix'])+suffix
def collate(items,pad_id,device):
    import torch
    width=max(len(x[0]) for x in items); ids,masks,labels=[],[],[]
    for x,y in items:
        n=width-len(x); ids.append(x+[pad_id]*n); masks.append([1]*len(x)+[0]*n); labels.append(y+[-100]*n)
    return tuple(torch.tensor(x,dtype=torch.long,device=device) for x in (ids,masks,labels))
def per_sequence_nll(logits,labels):
    import torch.nn.functional as F
    values=F.cross_entropy(logits[:,:-1,:].float().transpose(1,2),labels[:,1:],reduction='none',ignore_index=-100)
    return values.sum(1),(labels[:,1:]!=-100).sum(1)
def group_parameters(model):
    protected=set()
    for module in (model.get_input_embeddings(),model.get_output_embeddings()):
        if module is not None: protected.update(id(p) for p in module.parameters())
    groups=dict(hidden=[],aux_decay=[],aux_no_decay=[]); records=[]; seen=set()
    for name,p in model.named_parameters():
        if not p.requires_grad or id(p) in seen: continue
        seen.add(id(p))
        if id(p) in protected: key='aux_decay' if p.ndim>=2 else 'aux_no_decay'
        elif p.ndim==2: key='hidden'
        elif p.ndim<=1: key='aux_no_decay'
        else: raise ValueError('Unexpected parameter rank: '+name)
        groups[key].append(p); records.append(dict(name=name,shape=list(p.shape),numel=p.numel(),group=key))
    if not groups['hidden']: raise ValueError('No hidden matrices')
    if sum(x['numel'] for x in records)!=sum(p.numel() for p in model.parameters() if p.requires_grad):
        raise ValueError('Missing/duplicated parameters')
    return groups,records

def muon_class():
    import torch
    class LocalMuon(torch.optim.Optimizer):
        def __init__(self,params,lr,weight_decay=0.01,momentum=0.95,ns_steps=5,nesterov=True):
            super().__init__(params,dict(lr=lr,weight_decay=weight_decay,momentum=momentum,ns_steps=ns_steps,nesterov=nesterov))
        @torch.no_grad()
        def step(self,closure=None):
            if closure is not None: raise ValueError('Closures not used')
            for group in self.param_groups:
                for p in group['params']:
                    if p.grad is None: continue
                    if p.ndim!=2 or p.grad.is_sparse: raise ValueError('Expected dense matrix')
                    g=p.grad; state=self.state[p]
                    if 'momentum' not in state: state['momentum']=torch.zeros_like(p)
                    m=state['momentum']; beta=group['momentum']; m.lerp_(g,1-beta)
                    h=torch.lerp(g,m,beta) if group['nesterov'] else m
                    dtype=torch.bfloat16 if h.is_cuda and torch.cuda.is_bf16_supported() else torch.float32
                    x=h.to(dtype=dtype); transpose=x.shape[0]>x.shape[1]
                    if transpose: x=x.T
                    x=x/(x.norm()+1e-7)
                    for _ in range(group['ns_steps']):
                        a=x@x.T; b=-4.7750*a+2.0315*(a@a); x=3.4445*x+b@x
                    if transpose: x=x.T
                    scale=math.sqrt(max(1,p.shape[0]/p.shape[1]))
                    p.mul_(1-group['lr']*group['weight_decay']); p.add_(x.to(p.dtype),alpha=-group['lr']*scale)
    return LocalMuon


def sgdw_class():
    import torch
    class MatrixSGDW(torch.optim.Optimizer):
        """Zero-momentum hidden-matrix SGD with matched decoupled weight decay."""
        def __init__(self,params,lr,weight_decay=0.01):
            super().__init__(params,dict(lr=lr,weight_decay=weight_decay,momentum=0.0))
        @torch.no_grad()
        def step(self,closure=None):
            if closure is not None: raise ValueError('Closures not used')
            for group in self.param_groups:
                for p in group['params']:
                    if p.grad is None: continue
                    if p.grad.is_sparse: raise ValueError('Dense gradients required')
                    p.mul_(1-group['lr']*group['weight_decay'])
                    p.add_(p.grad,alpha=-group['lr'])
    return MatrixSGDW

def make_optimizers(model,method,hidden_lr,aux_lr):
    import torch
    g,records=group_parameters(model); aux=[]
    if g['aux_decay']: aux.append(dict(params=g['aux_decay'],lr=aux_lr,weight_decay=0.01))
    if g['aux_no_decay']: aux.append(dict(params=g['aux_no_decay'],lr=aux_lr,weight_decay=0.0))
    if method=='adamw':
        opts=[torch.optim.AdamW([dict(params=g['hidden'],lr=hidden_lr,weight_decay=0.01)]+aux,betas=(0.9,0.95),eps=1e-8)]
    elif method=='sgd': opts=[sgdw_class()(g['hidden'],lr=hidden_lr),torch.optim.AdamW(aux,betas=(0.9,0.95),eps=1e-8)]
    elif method=='muon': opts=[muon_class()(g['hidden'],lr=hidden_lr),torch.optim.AdamW(aux,betas=(0.9,0.95),eps=1e-8)]
    else: raise ValueError('Unknown optimizer')
    for opt in opts:
        for group in opt.param_groups: group['base_lr']=group['lr']
    return opts,records

def autocast(device,precision):
    import torch
    return torch.autocast(device_type='cuda',dtype=torch.bfloat16) if precision=='bf16' else contextlib.nullcontext()
def sync(device):
    if str(device).startswith('cuda'):
        import torch
        torch.cuda.synchronize()
def evaluate_model(model,rows,pad_id,device,precision,batch_size=16):
    import torch
    model.eval(); correct,total_nll,total_tokens,predictions=0,0.0,0,[]
    if batch_size<4: raise ValueError('--eval-batch-size must be at least 4 (one question has four candidates)')
    with torch.inference_mode():
        for start in range(0,len(rows),max(1,batch_size//4)):
            part=rows[start:start+max(1,batch_size//4)]
            ids,mask,labels=collate([sequence(x,k) for x in part for k in range(4)],pad_id,device)
            with autocast(device,precision):
                sums,counts=per_sequence_nll(model(input_ids=ids,attention_mask=mask,use_cache=False).logits,labels)
            nll=sums.reshape(-1,4).float().cpu().tolist(); counts=counts.reshape(-1,4).cpu().tolist()
            for i,row in enumerate(part):
                pred=min(range(4),key=lambda k:nll[i][k]); gold=row['gold']; correct+=int(pred==gold)
                total_nll+=nll[i][gold]; total_tokens+=counts[i][gold]
                predictions.append(dict(id=row['id'],predicted_label=LABELS[pred],answer_label=LABELS[gold],candidate_nll=nll[i]))
    if not rows or not total_tokens: raise ValueError('Empty evaluation')
    return dict(count=len(rows),accuracy=correct/len(rows),answer_nll=total_nll/total_tokens),predictions

def safe_name(value):
    import re
    return bool(re.fullmatch(r'[A-Za-z0-9_-]+',value))
def resolve_model(args):
    path=Path(args.model).resolve() if args.model else SOURCE_ROOT/'models/SmolLM2-135M'
    if not (path/'config.json').exists(): raise FileNotFoundError('Run model first, or supply --model with a local model directory')
    return path
def load_model(path,device):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    if tok.pad_token_id is None:
        if tok.eos_token_id is None: raise ValueError('No existing pad/eos token')
        tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
        use_safetensors=True,attn_implementation='eager')
    model.config.use_cache=False
    return model.to(device),tok
def save_checkpoint(model,tok,path):
    path.mkdir(parents=True,exist_ok=True); model.save_pretrained(str(path),safe_serialization=True); tok.save_pretrained(str(path))

def record_cuda_memory(output, label, device=None):
    import torch
    if not torch.cuda.is_available() or (device is not None and str(device)=='cpu'): return
    free,total=torch.cuda.mem_get_info()
    row=dict(recorded_at=now(),pid=os.getpid(),label=label,allocated_bytes=torch.cuda.memory_allocated(),
             reserved_bytes=torch.cuda.memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             device_free_bytes=free,device_total_bytes=total)
    with (Path(output)/'cuda_memory.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')

def release_cuda_memory():
    import torch
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def train(args):
    if args.batch_size<1 or args.micro_batch<1 or args.epochs<1: raise ValueError('Batch sizes/epochs must be positive')
    if args.max_steps is not None and args.max_steps<1: raise ValueError('--max-steps must be positive')
    if not safe_name(args.run_name): raise ValueError('Use letters/numbers/underscores/hyphens for run name')
    output=ROOT/'results'/args.run_name; output.mkdir(parents=True,exist_ok=False)
    release_cuda_memory()
    record_cuda_memory(output,'before_run')
    try: return train_inner(args,output)
    except Exception as exc:
        dump(output/'failed.json',dict(recorded_at=now(),error=repr(exc),status='failed'))
        try: record_cuda_memory(output,'failed')
        except Exception: pass
        raise
    finally:
        release_cuda_memory()
        try: record_cuda_memory(output,'after_run_cleanup')
        except Exception: pass


def train_inner(args,output):
    import torch,transformers
    started=time.perf_counter(); seed_all(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    precision='bf16' if device.type=='cuda' and torch.cuda.is_bf16_supported() else 'fp32'
    model_path=resolve_model(args); model,tok=load_model(model_path,device)
    record_cuda_memory(output,'model_loaded',device)
    rows=[encode(x,tok,args.max_length) for x in read_rows('train',args.train_limit)]
    dev=[encode(x,tok,args.max_length) for x in read_rows('validation',args.eval_limit)]
    if not rows or not dev: raise ValueError('Empty train/validation set')
    opts,groups=make_optimizers(model,args.optimizer,args.lr,args.aux_lr); dump(output/'parameter_groups.json',groups)
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),device=str(device),precision=precision)
    if device.type=='cuda':
        versions['gpu']=torch.cuda.get_device_name(0); torch.cuda.reset_peak_memory_stats()
    config=vars(args).copy(); config.update(recorded_at=now(),versions=versions,model_path=str(model_path),
        train_count=len(rows),validation_count=len(dev),candidate_suffix_lengths=[len(x) for x in rows[0]['candidates']],
        source_commit=MUON_COMMIT,test_used=False,checkpoint_resume_supported=False)
    config.pop('root',None)
    version_file=SOURCE_ROOT/'models/2026_10_\u6a21\u578b\u7248\u672c.json'
    config['model_version_record']=read_json(version_file) if version_file.exists() and model_path.resolve()==(SOURCE_ROOT/'models/SmolLM2-135M').resolve() else None
    dump(output/'config.json',config)
    baseline,_=evaluate_model(model,dev,tok.pad_token_id,device,precision,args.eval_batch_size)
    dump(output/'baseline_validation.json',baseline)
    record_cuda_memory(output,'baseline_complete',device)
    planned=math.ceil(len(rows)/args.batch_size)*args.epochs
    total=min(planned,args.max_steps) if args.max_steps else planned
    step,seconds,examples_seen,tokens_seen=0,0.0,0,0
    best=dict(answer_nll=float('inf')); last=None; log=output/'metrics.jsonl'
    for epoch in range(args.epochs):
        order=list(range(len(rows))); random.Random(args.seed+epoch).shuffle(order)
        for offset in range(0,len(order),args.batch_size):
            model.train(); batch=[rows[i] for i in order[offset:offset+args.batch_size]]
            denom=sum(len(row['candidates'][row['gold']]) for row in batch)
            warmup=max(1,math.ceil(total*0.05))
            factor=(step+1)/warmup if step<warmup else 0.5*(1+math.cos(math.pi*(step-warmup)/max(1,total-warmup)))
            for opt in opts:
                opt.zero_grad(set_to_none=True)
                for group in opt.param_groups: group['lr']=group['base_lr']*factor
            sync(device); tick=time.perf_counter(); loss_value=0.0
            for micro in range(0,len(batch),args.micro_batch):
                part=batch[micro:micro+args.micro_batch]
                ids,mask,labels=collate([sequence(x,x['gold']) for x in part],tok.pad_token_id,device)
                with autocast(device,precision):
                    sums,_=per_sequence_nll(model(input_ids=ids,attention_mask=mask,use_cache=False).logits,labels)
                    loss=sums.sum()/denom
                if not torch.isfinite(loss): raise FloatingPointError('Non-finite loss')
                loss.backward(); loss_value+=float(loss.detach())
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            for opt in opts: opt.step()
            sync(device); seconds+=time.perf_counter()-tick; step+=1; examples_seen+=len(batch)
            if step==1 or step%20==0: record_cuda_memory(output,'step_'+str(step),device)
            tokens_seen+=sum(len(sequence(x,x['gold'])[0]) for x in batch)
            event=dict(event='train',step=step,epoch=epoch+1,answer_nll=loss_value,examples_seen=examples_seen,
                       input_tokens_seen=tokens_seen,train_seconds=seconds,grad_norm_before_clip=float(norm),lr_factor=factor)
            with log.open('a',encoding='utf-8') as f: f.write(json.dumps(event)+'\n')
            if step==1 or step%20==0: print(args.run_name,'step',step,'NLL',round(loss_value,5),flush=True)
            if step>=total: break
        last,_=evaluate_model(model,dev,tok.pad_token_id,device,precision,args.eval_batch_size)
        with log.open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(event='validation',step=step,epoch=epoch+1,train_seconds=seconds,**last))+'\n')
        if last['answer_nll']<best['answer_nll']:
            best=dict(last,step=step,epoch=epoch+1)
            if args.phase=='final': save_checkpoint(model,tok,output/'best')
        if step>=total: break
    if args.phase=='final': save_checkpoint(model,tok,output/'last')
    sync(device)
    summary=dict(status='complete',optimizer=args.optimizer,phase=args.phase,seed=args.seed,lr=args.lr,steps=step,
        baseline_validation=baseline,best_validation=best,last_validation=last,train_seconds=seconds,
        end_to_end_seconds=time.perf_counter()-started,
        peak_memory_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,test_evaluated=False)
    dump(output/'summary.json',summary); print(json.dumps(summary,indent=2)); return summary

def evaluate_run(args):
    import torch
    if not safe_name(args.run_name): raise ValueError('Invalid run name')
    if args.split=='test' and not args.confirm_test: raise ValueError('Test held out: use --confirm-test after locking tuning')
    folder=ROOT/'results'/args.run_name; config=read_json(folder/'config.json')
    if config['phase']!='final': raise ValueError('Only final runs save model checkpoints')
    if args.split=='test' and (any(config[k] is not None for k in ['train_limit','eval_limit','max_steps']) or config['train_count']!=4957 or config['validation_count']!=500):
        raise ValueError('Limited pilots are not eligible for final test')
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    precision='bf16' if device.type=='cuda' and torch.cuda.is_bf16_supported() else 'fp32'
    for which in (['best','last'] if args.checkpoint=='both' else [args.checkpoint]):
        model,tok=load_model(folder/which,device)
        rows=[encode(x,tok,config['max_length']) for x in read_rows(args.split)]
        metrics,preds=evaluate_model(model,rows,tok.pad_token_id,device,precision,args.eval_batch_size)
        dump(folder/('evaluation_'+args.split+'_'+which+'.json'),dict(recorded_at=now(),split=args.split,checkpoint=which,**metrics))
        (folder/('predictions_'+args.split+'_'+which+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in preds),encoding='utf-8')
        print(which,metrics); del model,tok
        release_cuda_memory()

def selected_lrs():
    chosen={}; signatures=[]
    for method in ['adamw','muon']:
        items=[]
        for path in (ROOT/'results').glob('tune_'+method+'_*/summary.json'):
            item=read_json(path); cfg=read_json(path.parent/'config.json')
            if item.get('status')!='complete' or item.get('phase')!='tune': continue
            if any(cfg[k] is not None for k in ['train_limit','eval_limit','max_steps']): continue
            if cfg['epochs']!=2 or cfg['seed']!=0 or cfg['train_count']!=4957 or cfg['validation_count']!=500:
                raise ValueError('Tuning run does not use the expected full-data protocol')
            signatures.append(tuple(json.dumps(cfg.get(k),sort_keys=True) for k in
                ['batch_size','micro_batch','max_length','aux_lr','model_path','model_version_record','eval_batch_size','cpu']))
            items.append(item)
        expected_grid={'adamw':{1e-5,3e-5,1e-4},'muon':{2e-4,1e-3,5e-3}}[method]
        if len(items)!=3 or {x['lr'] for x in items}!=expected_grid: raise ValueError('Expected exactly 3 full tuning runs for '+method+', found '+str(len(items)))
        chosen[method]=min(items,key=lambda x:(x['best_validation']['answer_nll'],x['best_validation']['epoch'],x['lr']))['lr']
    if len(set(signatures))!=1: raise ValueError('Tuning runs disagree on model/data or shared settings')
    dump(ROOT/'results/2026_10_\u9501\u5b9a\u5b66\u4e60\u7387.json',dict(recorded_at=now(),selected_lrs=chosen,test_used=False))
    return chosen

def run_train_subprocess(args):
    # A fresh process per run prevents allocator/model state crossing trial boundaries.
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--root',str(ROOT),
        'train','--optimizer',args.optimizer,'--run-name',args.run_name,'--lr',str(args.lr),
        '--seed',str(args.seed),'--epochs',str(args.epochs),'--phase',args.phase,
        '--batch-size',str(args.batch_size),'--micro-batch',str(args.micro_batch),
        '--eval-batch-size',str(args.eval_batch_size),'--max-length',str(args.max_length),
        '--aux-lr',str(args.aux_lr)]
    if args.model is not None: command+=['--model',str(args.model)]
    if args.cpu: command+=['--cpu']
    child=subprocess.Popen(command,cwd=str(ROOT))
    print('Isolated training process:',args.run_name,'pid=',child.pid,flush=True)
    returncode=child.wait()
    folder=ROOT/'results'/args.run_name
    if folder.exists(): dump(folder/'process_isolation.json',dict(pid=child.pid,returncode=returncode,command=command,finished_at=now()))
    if returncode: raise subprocess.CalledProcessError(returncode,command)
    result=read_json(folder/'summary.json')
    if result.get('status')!='complete': raise ValueError('Child did not complete: '+args.run_name)
    return result

def sweep(args):
    if args.stage=='tune':
        grids=dict(adamw=[1e-5,3e-5,1e-4],muon=[2e-4,1e-3,5e-3])
        jobs=[(method,lr,0,2,'tune_'+method+'_'+str(i)) for method,grid in grids.items() for i,lr in enumerate(grid)]
    else:
        chosen=selected_lrs()
        reference=read_json(ROOT/'results/tune_adamw_0/config.json')
        for key in ['batch_size','micro_batch','max_length','aux_lr','eval_batch_size','cpu']:
            if reference.get(key)!=getattr(args,key):
                raise ValueError('Final settings must match tuning: '+key)
        if str(resolve_model(args).resolve())!=reference['model_path']:
            raise ValueError('Final model path must match tuning')
        jobs=[(method,chosen[method],seed,5,'final_'+method+'_seed'+str(seed))
            for method in ['adamw','muon'] for seed in [17,29,43]]
    for method,lr,seed,epochs,name in jobs:
        local=argparse.Namespace(**vars(args)); local.optimizer,local.lr,local.seed,local.epochs=method,lr,seed,epochs
        local.run_name,local.phase=name,args.stage; local.train_limit=local.eval_limit=local.max_steps=None
        folder=ROOT/'results'/name
        if folder.exists() and args.resume:
            old=read_json(folder/'config.json'); summary=read_json(folder/'summary.json')
            keys=['optimizer','lr','seed','epochs','phase','batch_size','micro_batch','max_length','aux_lr']
            if summary.get('status')!='complete' or any(old[k]!=getattr(local,k) for k in keys):
                raise ValueError('Existing run does not match requested protocol: '+name)
            if any(old[k] is not None for k in ['train_limit','eval_limit','max_steps']):
                raise ValueError('Cannot resume a tuning/final sweep from a limited pilot')
            print('Verified completed run; skipping:',name); continue
        run_train_subprocess(local)

def compare():
    results=ROOT/'results'; rows=[]
    for p in sorted(results.glob('*/summary.json')):
        s=read_json(p)
        if s.get('status')!='complete': continue
        row=dict(run=p.parent.name,optimizer=s['optimizer'],phase=s['phase'],seed=s['seed'],lr=s['lr'],steps=s['steps'],
            validation_nll=s['best_validation']['answer_nll'],validation_accuracy=s['best_validation']['accuracy'],
            train_seconds=s['train_seconds'],peak_memory_bytes=s['peak_memory_bytes'])
        for ck in ['best','last']:
            test=p.parent/('evaluation_test_'+ck+'.json')
            if test.exists():
                t=read_json(test); row['test_accuracy_'+ck]=t['accuracy']; row['test_nll_'+ck]=t['answer_nll']
        rows.append(row)
    if not rows: raise ValueError('No completed real runs to summarize')
    fields=['run','optimizer','phase','seed','lr','steps','validation_nll','validation_accuracy','train_seconds','peak_memory_bytes',
            'test_accuracy_best','test_nll_best','test_accuracy_last','test_nll_last']
    with (results/'2026_10_\u5b9e\u9a8c\u6c47\u603b.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    aggregates=[]
    for method in ['adamw','muon']:
        subset=[r for r in rows if r['phase']=='final' and r['optimizer']==method]
        for key in ['test_accuracy_best','test_accuracy_last','test_nll_best','test_nll_last']:
            values=[r[key] for r in subset if key in r]
            if values: aggregates.append(dict(optimizer=method,metric=key,n=len(values),mean=statistics.mean(values),
                sample_std=statistics.stdev(values) if len(values)>1 else None))
    dump(results/'2026_10_\u79cd\u5b50\u7edf\u8ba1.json',aggregates)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for event,key,name in [('train','answer_nll','train_nll'),('validation','answer_nll','validation_nll'),
                               ('validation','accuracy','validation_accuracy'),('validation','answer_nll','validation_nll_time')]:
            fig,ax=plt.subplots(figsize=(8,5)); lines=0
            for row in rows:
                if row['phase']!='final': continue
                events=[json.loads(x) for x in (results/row['run']/'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
                events=[x for x in events if x['event']==event]
                x_key='train_seconds' if name.endswith('_time') else 'step'
                ax.plot([x[x_key] for x in events],[x[key] for x in events],label=row['run']); lines+=1
            ax.set_xlabel('Train seconds' if name.endswith('_time') else 'Optimizer updates'); ax.set_ylabel(name); ax.grid(alpha=0.25)
            if lines: ax.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(results/('2026_10_'+name+'.png'),dpi=180); plt.close(fig)
    except ImportError: print('matplotlib unavailable; CSV and JSON still saved')
    print('Saved summaries. Missing test results remain blank, not zero.')

def smoke():
    """Synthetic CPU test only. No real QA training, downloads or benchmark score."""
    import torch
    from transformers import LlamaConfig,LlamaForCausalLM
    torch.set_num_threads(1); checks=[]
    for method in ['adamw','muon']:
        seed_all(3)
        cfg=LlamaConfig(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                        num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64,tie_word_embeddings=True)
        model=LlamaForCausalLM(cfg); opts,groups=make_optimizers(model,method,1e-3,3e-4)
        fake=[dict(id='SYNTHETIC_'+str(i),prefix=[1,6+i,9],candidates=[[20],[21],[22],[23]],gold=i%4) for i in range(4)]
        ids,masks,labels=collate([sequence(x,x['gold']) for x in fake],0,'cpu')
        before=model.model.layers[0].mlp.gate_proj.weight.detach().clone()
        for opt in opts: opt.zero_grad(set_to_none=True)
        sums,counts=per_sequence_nll(model(input_ids=ids,attention_mask=masks).logits,labels)
        loss=sums.sum()/counts.sum(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        for opt in opts: opt.step()
        assert torch.isfinite(loss)
        assert not torch.equal(before,model.model.layers[0].mlp.gate_proj.weight)
        assert all(torch.isfinite(x).all() for x in model.parameters())
        metrics,preds=evaluate_model(model,fake,0,'cpu','fp32',batch_size=8)
        assert len(preds)==4 and metrics['count']==4 and sum(counts.tolist())==4
        input_id=id(model.get_input_embeddings().weight)
        assert input_id==id(model.get_output_embeddings().weight)
        grouped,_=group_parameters(model)
        assert sum(id(x)==input_id for group in grouped.values() for x in group)==1
        checks.append(dict(optimizer=method,finite_loss=True,hidden_weight_changed=True,
                           candidate_scoring_count=4,tied_weights_counted_once=True))
    record=dict(recorded_at=now(),kind='synthetic_cpu_smoke_only',status='passed',
        real_qa_training_run=False,official_model_loaded=False,checks=checks,
        torch=torch.__version__,python=platform.python_version())
    dump(ROOT/'results/2026_10_\u7a0b\u5e8f\u5192\u70df\u68c0\u67e5.json',record); print(json.dumps(record,indent=2))

def check_model(args):
    from transformers import AutoTokenizer
    path=resolve_model(args)
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    stats={}; suffixes={key:tok.encode(' '+key,add_special_tokens=False) for key in LABELS}
    for split in EXPECTED:
        lengths=[]; too_long=[]
        for row in read_rows(split):
            prefix=tok.encode(prompt(row),add_special_tokens=False)
            length=len(prefix)+max(len(x) for x in suffixes.values()); lengths.append(length)
            if length>args.max_length: too_long.append(row['id'])
        stats[split]=dict(count=len(lengths),max_tokens=max(lengths),overlength_count=len(too_long),overlength_ids=too_long)
    record=dict(recorded_at=now(),candidate_token_ids=suffixes,max_length=args.max_length,splits=stats,
                model_weights_loaded=False,training_run=False)
    dump(ROOT/'data/2026_10_\u5206\u8bcd\u957f\u5ea6\u5ba1\u8ba1.json',record)
    print(json.dumps(record,ensure_ascii=False,indent=2))
    if any(not x for x in suffixes.values()): raise ValueError('Empty candidate encoding')
    if any(x['overlength_count'] for x in stats.values()):
        raise ValueError('Overlength inputs found; increase --max-length for every method consistently')

def test_all(args):
    if not args.confirm_test: raise ValueError('Use --confirm-test only after completing tuning and final training')
    locked=read_json(ROOT/'results/2026_10_\u9501\u5b9a\u5b66\u4e60\u7387.json')['selected_lrs']
    names=['final_'+method+'_seed'+str(seed) for method in ['adamw','muon'] for seed in [17,29,43]]
    # Validate the complete set before touching any held-out test sample.
    for name in names:
        folder=ROOT/'results'/name; summary=read_json(folder/'summary.json'); cfg=read_json(folder/'config.json')
        if summary['status']!='complete' or summary['phase']!='final' or cfg['lr']!=locked[cfg['optimizer']]:
            raise ValueError('Final run does not match locked protocol: '+name)
    for name in names:
        evaluate_run(argparse.Namespace(run_name=name,split='test',checkpoint='both',confirm_test=True,
                                       cpu=args.cpu,eval_batch_size=args.eval_batch_size))

def matrix_check():
    """Optional small mathematical simulation; separate from the knowledge-QA benchmark."""
    import torch
    torch.manual_seed(11); dtype=torch.float64
    a=torch.randn(24,16,dtype=dtype)/math.sqrt(24)
    b=torch.randn(24,8,dtype=dtype); w=torch.zeros(16,8,dtype=dtype); ordinary=w.clone()
    smooth=float(torch.linalg.matrix_norm(a,ord=2)**2); eta=0.01; rows=[]; nuclear_sum=0.0
    def value(x): return float(0.5*((a@x-b)**2).sum())
    initial=value(w)
    for step in range(100):
        g=a.T@(a@w-b); u,sigma,vh=torch.linalg.svd(g,full_matrices=False)
        active=sigma>1e-12
        direction=u[:,active]@vh[active,:]
        before=value(w); nuclear=float(sigma.sum()); rank=int(active.sum())
        candidate=w-eta*direction; upper=before-eta*nuclear+smooth*eta**2*rank/2
        after=value(candidate)
        if after>upper+1e-8: raise AssertionError('Smoothness descent inequality failed')
        nuclear_sum+=nuclear; w=candidate
        ordinary-=0.5/smooth*(a.T@(a@ordinary-b))
        rows.append(dict(step=step+1,polar_loss=after,gradient_descent_loss=value(ordinary)))
    upper=initial/(eta*100)+smooth*min(w.shape)*eta/2
    if nuclear_sum/100>upper+1e-8: raise AssertionError('Summed stationarity bound failed')
    folder=ROOT/'results/matrix_check'; folder.mkdir(parents=True,exist_ok=False)
    with (folder/'2026_10_\u77e9\u9635\u5b9e\u9a8c.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    dump(folder/'2026_10_\u77e9\u9635\u6838\u67e5.json',dict(recorded_at=now(),kind='small_matrix_simulation',
        qa_experiment=False,steps=100,smoothness_checks_passed=True,summed_bound_passed=True,
        note='Different methods have separately defined step scales; this is not a QA performance comparison.'))
    print('Matrix checks passed. This is NOT knowledge-QA performance.')

def common(p):
    p.add_argument('--model',default=None,help='Existing local model directory (optional)')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--micro-batch',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--eval-batch-size',type=int,default=16)
    p.add_argument('--max-length',type=int,default=256)
    p.add_argument('--aux-lr',type=float,default=3e-5)

def main():
    global ROOT
    p=argparse.ArgumentParser(description='Small knowledge QA: download, smoke, train, evaluate and plot')
    p.add_argument('--root',type=Path,default=ROOT)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ['doctor','data','check-data','model','smoke','compare','matrix-check']: sub.add_parser(name)
    t=sub.add_parser('check-model'); t.add_argument('--model',default=None); t.add_argument('--max-length',type=int,default=256)
    t=sub.add_parser('test-all'); t.add_argument('--confirm-test',action='store_true'); t.add_argument('--cpu',action='store_true'); t.add_argument('--eval-batch-size',type=int,default=16)
    t=sub.add_parser('train'); common(t)
    t.add_argument('--optimizer',required=True,choices=['adamw','muon','sgd'])
    t.add_argument('--run-name',required=True)
    t.add_argument('--lr',required=True,type=float)
    t.add_argument('--seed',type=int,default=17)
    t.add_argument('--epochs',type=int,default=5)
    t.add_argument('--phase',choices=['pilot','tune','final'],default='pilot')
    t.add_argument('--train-limit',type=int)
    t.add_argument('--eval-limit',type=int)
    t.add_argument('--max-steps',type=int)
    t=sub.add_parser('sweep'); common(t); t.add_argument('--stage',required=True,choices=['tune','final']); t.add_argument('--resume',action='store_true')
    t=sub.add_parser('evaluate')
    t.add_argument('--run-name',required=True)
    t.add_argument('--split',choices=['validation','test'],default='validation')
    t.add_argument('--checkpoint',choices=['best','last','both'],default='both')
    t.add_argument('--confirm-test',action='store_true')
    t.add_argument('--cpu',action='store_true')
    t.add_argument('--eval-batch-size',type=int,default=16)
    args=p.parse_args()
    ROOT=Path(args.root).resolve()
    os.environ.setdefault('HF_HOME',str(ROOT/'models/hf_cache'))
    handlers=dict(doctor=doctor,data=prepare_data,**{'check-data':audit_data},model=download_model,smoke=smoke,compare=compare,**{'matrix-check':matrix_check})
    if args.command in handlers: handlers[args.command]()
    elif args.command=='check-model': check_model(args)
    elif args.command=='test-all': test_all(args)
    elif args.command=='train': train(args)
    elif args.command=='sweep': sweep(args)
    elif args.command=='evaluate': evaluate_run(args)

if __name__=='__main__': main()
