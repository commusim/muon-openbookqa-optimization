# -*- coding: utf-8 -*-
"""Serial supplement controller. Resumes completed runs and archives interrupted partial outputs."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,subprocess,sys,time,os,html,shutil
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'; RUNNER=ROOT/'code/2026_11_QA补充实验.py'
STATE=ROOT/'2026_11_补充实验状态.json'; PAGE=ROOT/'2026_11_补充实验进度.html'
PROTOCOL=json.loads((ROOT/'2026_11_补充实验协议.json').read_text(encoding='utf-8'))
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
state=dict(status='running',phase='preflight',created_at=now(),updated_at=now(),controller_pid=os.getpid(),completed_runs=[],test_complete=False,source_project=PROTOCOL['source_project'])
if STATE.exists():
    try:
        prior=read(STATE)
        state.update(prior)
        state['resume_count']=int(prior.get('resume_count',0))+1
    except Exception:
        state['state_recovery_note']='Existing state was unreadable; initialized a new state.'
def update(**kw):
    state.update(kw);state['updated_at']=now()
    if state.get('current_run'):
        f=RESULTS/state['current_run']/'metrics.jsonl'
        if f.exists():
            lines=f.read_text(encoding='utf-8').splitlines()
            if lines:
                e=json.loads(lines[-1]);state['current_step']=e.get('step');state['last_event']=e
    STATE.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    body=html.escape(json.dumps(state,ensure_ascii=False,indent=2))
    PAGE.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="20"><title>优化补充实验进度</title><style>body{max-width:1050px;margin:32px auto;padding:0 20px;font:16px/1.65 system-ui;background:#f5f7fb;color:#17233c}pre{background:white;padding:20px;border:1px solid #dce3ed;border-radius:12px;overflow:auto;white-space:pre-wrap}a{color:#225de6}</style><h1>优化补充实验进度</h1><p>新增：SGD-W隐藏矩阵＋相同辅助AdamW，三次学习率调参、三个正式种子。CPU受控原始SGD另行验证理论上界。</p><p>已有AdamW/Muon结果保持原样。该补充是在已有测试结果后固定的回顾性实验；测试不参与SGD选模。显卡已有任务不会被停止。</p><p><a href="../analysis/2026_11_优化作业完成度与理论对应复核.md">完成度与理论对应</a> · <a href="2026_11_补充实验协议.json">固定协议</a> · <a href="../2026_09_全部总览.html">系统总入口</a></p><pre>'+body+'</pre></html>',encoding='utf-8')
def gpu():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    free,util=(int(x.strip()) for x in raw.splitlines()[0].split(','));return free,util

def wait_gpu():
    good=0;lastprint=0
    while good<2:
        free,util=gpu();ready=free>=2800 and util<=20
        good=good+1 if ready else 0
        update(phase='waiting_for_gpu',gpu_free_mib=free,gpu_utilization_percent=util)
        if time.monotonic()-lastprint>55:
            print(now(),'Waiting for GPU:',free,'MiB free, utilization',util,'%',flush=True);lastprint=time.monotonic()
        if good<2:time.sleep(10)

def execute(args,name,stage,use_gpu=True):
    if use_gpu:wait_gpu()
    command=[sys.executable,'-X','utf8',str(RUNNER),'--root',str(ROOT)]+args
    logfile=RESULTS/(name+'.log');print(now(),'Launching',name,flush=True)
    update(phase=stage,current_run=name,current_step=0)
    env=os.environ.copy();env['PYTHONUTF8']='1';env['TOKENIZERS_PARALLELISM']='false'
    with logfile.open('w',encoding='utf-8') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=str(ROOT))
        update(child_pid=child.pid)
        lastprint=0
        while child.poll() is None:
            update()
            if time.monotonic()-lastprint>55:
                print(now(),stage,name,'step',state.get('current_step',0),flush=True);lastprint=time.monotonic()
            time.sleep(5)
        code=child.returncode
    update(child_pid=None)
    if code:raise RuntimeError(f'{name} exited {code}; see {logfile}')
    return code

def archive_incomplete(out,name):
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%dT%H%M%S')
    target=RESULTS/'interrupted'/(name+'_'+stamp)
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.move(str(out),str(target))
    state.setdefault('archived_incomplete',[]).append(dict(name=name,archived_to=str(target.relative_to(ROOT)),archived_at=now()))
    print('Archived interrupted partial run to',target,flush=True)

COMMON=['--batch-size','64','--micro-batch','2','--eval-batch-size','4','--max-length','256','--aux-lr','0.00003']
def train(name,lr,seed,epochs,phase):
    out=RESULTS/name;summary=out/'summary.json'
    if summary.exists():
        c=read(out/'config.json');s=read(summary)
        assert s['status']=='complete' and c['optimizer']=='sgd' and c['lr']==lr and c['seed']==seed and c['epochs']==epochs
        assert c['batch_size']==64 and c['micro_batch']==2 and c['max_length']==256 and c['train_limit'] is None
        print('Verified complete; skip',name,flush=True)
    else:
        if out.exists():archive_incomplete(out,name)
        execute(['train','--optimizer','sgd','--run-name',name,'--lr',str(lr),'--seed',str(seed),'--epochs',str(epochs),'--phase',phase]+COMMON,name,phase)
    if name not in state['completed_runs']:state['completed_runs'].append(name)
    update()

if STATE.exists():
    prior=read(STATE)
    if prior.get('status')=='complete':raise SystemExit('Supplement already complete')
    update(status='running',phase='recovering',error=None,failed_at=None,controller_pid=os.getpid())
try:
    assert shutil.disk_usage(ROOT).free>5*1024**3,'At least 5GiB free disk required'
    update()
    # CPU test checks the new update rule, parameter partition and auxiliary equivalence.
    import importlib.util,torch,copy
    spec=importlib.util.spec_from_file_location('sgd_supplement',RUNNER);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.embedding=torch.nn.Embedding(5,3);self.hidden=torch.nn.Linear(3,3);self.norm=torch.nn.LayerNorm(3)
        def get_input_embeddings(self):return self.embedding
        def get_output_embeddings(self):return self.embedding
    torch.manual_seed(23);a=Tiny();b=copy.deepcopy(a)
    oa,groups=r.make_optimizers(a,'sgd',.1,3e-5);ob,_=r.make_optimizers(b,'adamw',.1,3e-5)
    before=a.hidden.weight.detach().clone()
    for p in a.parameters():p.grad=torch.full_like(p,.2)
    for p in b.parameters():p.grad=torch.full_like(p,.2)
    for opt in oa:opt.step()
    for opt in ob:opt.step()
    assert torch.allclose(a.hidden.weight,before*(1-.1*.01)-.1*.2,atol=1e-7)
    assert torch.equal(a.embedding.weight,b.embedding.weight)
    assert torch.equal(a.norm.weight,b.norm.weight)
    (RESULTS/'2026_11_SGD更新核验.json').write_text(json.dumps(dict(checked_at=now(),hidden_decoupled_sgd_formula_passed=True,auxiliary_adamw_matches_original=True,parameter_partition=groups),ensure_ascii=False,indent=2),encoding='utf-8')
    del a,b,oa,ob
    # All choices are frozen before any supplementary test evaluation.
    for i,lr in enumerate(PROTOCOL['tuning']['lrs']):
        try:
            train('tune_sgd_'+str(i),lr,0,2,'tune')
        except Exception as exc:
            state.setdefault('tuning_failures',[]).append(dict(index=i,lr=lr,failed_at=now(),error=repr(exc)))
            update()
            print('Tuning candidate failed and was recorded:',lr,repr(exc),flush=True)
    tuning=[]
    for i in range(3):
        p=RESULTS/('tune_sgd_'+str(i))/'summary.json'
        if p.exists():tuning.append(read(p))
    if len(tuning)<2:raise RuntimeError('Fewer than two valid SGD tuning candidates; do not auto-select an untested learning rate')
    chosen=min(tuning,key=lambda s:(s['best_validation']['answer_nll'],s['best_validation']['epoch'],s['lr']))['lr']
    (RESULTS/'2026_11_SGD锁定学习率.json').write_text(json.dumps(dict(locked_at=now(),selected_lr=chosen,criterion='validation answer NLL',test_used=False,tuning=tuning),ensure_ascii=False,indent=2),encoding='utf-8')
    update(selected_lr=chosen)
    for seed in PROTOCOL['formal']['seeds']:train('final_sgd_seed'+str(seed),chosen,seed,5,'final')
    update(formal_training_complete=True)
    for seed in PROTOCOL['formal']['seeds']:
        name='final_sgd_seed'+str(seed)
        if all((RESULTS/name/('evaluation_test_'+w+'.json')).exists() for w in ('best','last')):continue
        execute(['evaluate','--run-name',name,'--split','test','--checkpoint','both','--confirm-test','--eval-batch-size','4'],name,'test')
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/'code/2026_11_生成三方法报告.py')],check=True,cwd=str(ROOT))
    update(status='complete',phase='complete',test_complete=True,finished_at=now(),current_run=None)
    print('ALL SUPPLEMENTARY QA EXPERIMENTS COMPLETE',now(),flush=True)
except Exception as exc:
    update(status='failed',error=repr(exc),failed_at=now());raise
