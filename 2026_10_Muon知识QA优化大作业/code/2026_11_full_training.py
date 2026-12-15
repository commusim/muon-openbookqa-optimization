# -*- coding: utf-8 -*-
"""Sequential full experiment, durable logs, status dashboard and automatic final report."""
import argparse,subprocess,sys,time,json,html,os,statistics
from pathlib import Path
from datetime import datetime,timezone,timedelta
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);a=p.parse_args();project=a.project.resolve();results=project/'results';code=project/'code/2026_10_\u5b9e\u9a8c.py';status_path=results/'2026_11_\u5b8c\u6574\u5b9e\u9a8c\u72b6\u6001.json';dashboard=project/'2026_11_\u8bad\u7ec3\u8fdb\u5ea6.html'
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def save(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def completed_runs():
 out=[]
 for folder in sorted(results.iterdir()):
  if not folder.is_dir() or not folder.name.startswith(('tune_','final_')):continue
  row=dict(run=folder.name,status='running',step=None,validation_nll=None,validation_accuracy=None)
  try:
   if (folder/'failed.json').exists():row['status']='failed'
   elif (folder/'summary.json').exists():
    s=read(folder/'summary.json');row.update(status=s['status'],step=s['steps'],validation_nll=s['best_validation']['answer_nll'],validation_accuracy=s['best_validation']['accuracy'])
   elif (folder/'metrics.jsonl').exists():
    for line in reversed((folder/'metrics.jsonl').read_text(encoding='utf-8').splitlines()):
     try:row['step']=json.loads(line)['step'];break
     except (ValueError,KeyError):pass
  except (ValueError,OSError):pass
  out.append(row)
 return out
state=dict(started_at=now(),controller_pid=os.getpid(),status='running',phase='initializing',child_pid=None,formal_training_complete=False,test_complete=False)
def update():
 state['updated_at']=now();state['runs']=completed_runs();state['completed_training_runs']=sum(x['status']=='complete' for x in state['runs']);save(status_path,state)
 rows=''.join('<tr><td>'+html.escape(str(x['run']))+'</td><td>'+str(x['status'])+'</td><td>'+str(x['step'])+'</td><td>'+str(x['validation_nll'])+'</td><td>'+str(x['validation_accuracy'])+'</td></tr>' for x in state['runs'])
 text='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="30"><title>Muon\u5b9e\u9a8c\u8fdb\u5ea6</title><style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;max-width:1100px;margin:30px auto;padding:18px;color:#203047}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left}table{border-collapse:collapse;width:100%}code{background:#eee}</style><h1>Muon\u4e0eAdamW\uff1a\u5b8c\u6574\u8bad\u7ec3\u8fdb\u5ea6</h1><p>\u66f4\u65b0\uff1a'''+html.escape(now())+'</p><p>\u72b6\u6001\uff1a'+html.escape(state['status'])+'\uff1b\u9636\u6bb5\uff1a'+html.escape(state['phase'])+'\uff1b\u5b8c\u6210\u8bad\u7ec3 '+str(state['completed_training_runs'])+'/12\u3002</p><p>\u987a\u5e8f\uff1a6\u6b21\u8c03\u53c2 \u2192 \u9501\u5b9a\u5b66\u4e60\u7387 \u2192 6\u6b21\u6b63\u5f0f\u8bad\u7ec3 \u2192 \u6700\u7ec8\u6d4b\u8bd5 \u2192 \u6c47\u603b\u4e0e\u5199\u56de\u62a5\u544a\u3002\u9875\u9762\u6bcf30\u79d2\u5237\u65b0\u3002\u51fa\u73b0\u5931\u8d25\u4f1a\u505c\u6b62\uff0c\u4e0d\u4f1a\u5077\u5077\u6362\u6a21\u578b\u6216\u6539\u5b9e\u9a8c\u8bbe\u7f6e\u3002</p><table><tr><th>\u8fd0\u884c</th><th>\u72b6\u6001</th><th>\u66f4\u65b0\u6b65\u6570</th><th>\u6700\u4f73\u9a8c\u8bc1\u635f\u5931</th><th>\u5bf9\u5e94\u6b63\u786e\u7387</th></tr>'+rows+'</table><p>\u8fd9\u91cc\u662f\u9a8c\u8bc1\u7ed3\u679c\uff0c\u4e0d\u662f\u6700\u7ec8\u6d4b\u8bd5\u6392\u540d\uff1b\u540c\u4e00\u6761\u4ef6\u4e0b\u5168\u90e8\u6b63\u5f0f\u8fd0\u884c\u5b8c\u6210\u540e\u518d\u5206\u6790\u3002</p><p><a href="docs/2026_11_\u6982\u7387\u4f18\u5316\u7406\u8bba\u4e0eQA\u9010\u6b65\u5206\u6790.md">\u7406\u8bba\u4e0e\u771f\u5b9e\u8ba1\u7b97\u6848\u4f8b</a> \xb7 <a href="docs/2026_11_\u5b8c\u6574\u8bad\u7ec3\u7ed3\u679c\u4e0e\u7efc\u5408\u5206\u6790.md">\u5b8c\u6574\u7ed3\u679c\u62a5\u544a</a> \xb7 <a href="results/2026_11_\u5b8c\u6574\u5b9e\u9a8c\u72b6\u6001.json">\u539f\u59cb\u72b6\u6001\u8bb0\u5f55</a></p>'
 if state.get('error'):text+='<p>\u5931\u8d25\u539f\u56e0\uff1a'+html.escape(state['error'])+'</p>'
 dashboard.write_text(text,encoding='utf-8')
def execute(phase,arguments):
 state.update(phase=phase);update();log=results/('2026_11_'+phase+'.log')
 with log.open('a',encoding='utf-8') as out:
  out.write('\nStarted '+now()+'\n');out.flush()
  child=subprocess.Popen([sys.executable,'-u',str(code)]+arguments,cwd=str(project),stdout=out,stderr=subprocess.STDOUT)
  state['child_pid']=child.pid;update()
  while child.poll() is None:time.sleep(15);update()
  state['child_pid']=None
  if child.returncode:raise RuntimeError(phase+' failed, exit='+str(child.returncode)+'; inspect '+str(log))
 update()
def final_report():
 selected=read(results/'2026_10_\u9501\u5b9a\u5b66\u4e60\u7387.json');agg=read(results/'2026_10_\u79cd\u5b50\u7edf\u8ba1.json')
 lines=['# \u5b8c\u6574\u8bad\u7ec3\u7ed3\u679c\u4e0e\u7406\u8bba\u6848\u4f8b\u7efc\u5408\u5206\u6790','', '\u66f4\u65b0\uff1a'+now()+'\u3002\u72b6\u6001\uff1a6\u6b21\u8c03\u53c2\u30016\u6b21\u6b63\u5f0f\u8bad\u7ec3\u53ca\u5168\u90e8\u6700\u7ec8\u6d4b\u8bd5\u5df2\u5b8c\u6210\u3002','', '## 1. \u56fa\u5b9a\u7684\u6bd4\u8f83\u6761\u4ef6','', '\u540c\u4e00SmolLM2-135M\u955c\u50cf\u5feb\u7167\uff0cOpenBookQA\u5b98\u65b9\u5212\u52064,957/500/500\uff1b\u5168\u53c2\u6570\u5fae\u8c03\uff1b\u6709\u6548batch64\uff0cmicro-batch2\uff0c\u8bc4\u4f30batch4\uff0c\u6700\u5927\u957f\u5ea6256\uff1bBF16\u81ea\u52a8\u6df7\u5408\u7cbe\u5ea6\uff1bAdamW\u8f85\u52a9\u53c2\u6570\u5b66\u4e60\u73873e-5\u3002\u6bcf\u4e2a\u65b9\u6cd5\u54043\u6b21\u5b66\u4e60\u7387\u5c1d\u8bd5\uff0c\u6bcf\u6b212\u8f6e\uff0c\u518d\u4ee5\u79cd\u5b5017/29/43\u5404\u8bad\u7ec35\u8f6e\u3002','', '\u5b66\u4e60\u7387\u4ec5\u6309\u9a8c\u8bc1\u96c6\u7b54\u6848NLL\u9009\u53d6\uff1a`'+json.dumps(selected['selected_lrs'])+'`\u3002\u6d4b\u8bd5\u96c6\u5728\u5168\u90e8\u914d\u7f6e\u4e0e\u6a21\u578b\u9009\u62e9\u5b8c\u6210\u540e\u4f7f\u7528\u3002','', '## 2. \u6bcf\u6b21\u6b63\u5f0f\u8fd0\u884c\u7684\u7ed3\u679c','', '| \u65b9\u6cd5 | \u79cd\u5b50 | \u5b66\u4e60\u7387 | best\u6d4b\u8bd5\u6b63\u786e\u7387 | last\u6d4b\u8bd5\u6b63\u786e\u7387 | best\u6d4b\u8bd5NLL | \u8bad\u7ec3\u79d2\u6570 | \u5cf0\u503c\u5df2\u5206\u914dGiB |','|---|---:|---:|---:|---:|---:|---:|---:|']
 diffs=[]
 for method in ['adamw','muon']:
  for seed in [17,29,43]:
   f=results/('final_'+method+'_seed'+str(seed));s=read(f/'summary.json');b=read(f/'evaluation_test_best.json');last=read(f/'evaluation_test_last.json')
   lines.append('| '+method+' | '+str(seed)+' | '+str(s['lr'])+' | '+format(b['accuracy'],'.2%')+' | '+format(last['accuracy'],'.2%')+' | '+format(b['answer_nll'],'.6f')+' | '+format(s['train_seconds'],'.1f')+' | '+format(s['peak_memory_bytes']/2**30,'.3f')+' |')
 for seed in [17,29,43]:
  m=read(results/('final_muon_seed'+str(seed))/'evaluation_test_best.json')['accuracy'];d=read(results/('final_adamw_seed'+str(seed))/'evaluation_test_best.json')['accuracy'];diffs.append(m-d)
 lines+=['','## 3. \u4e09\u4e2a\u79cd\u5b50\u7684\u7edf\u8ba1','','\u4ee5\u4e0b\u4e3a\u5e73\u5747\u503c\u4e0e\u6837\u672c\u6807\u51c6\u5dee\uff0c\u4e0d\u662f\u7f6e\u4fe1\u533a\u95f4\uff0c\u4e5f\u6ca1\u6709\u5ba3\u79f0\u7edf\u8ba1\u663e\u8457\u3002\u6d4b\u8bd5500\u9898\uff0c\u6bcf\u4e2a\u79cd\u5b50\u591a\u7b54\u5bf91\u9898\u5bf9\u5e940.2\u4e2a\u767e\u5206\u70b9\u3002','','| \u65b9\u6cd5 | \u6307\u6807 | n | \u5e73\u5747\u503c | \u6837\u672c\u6807\u51c6\u5dee |','|---|---|---:|---:|---:|']
 for row in agg:
  lines.append('| '+row['optimizer']+' | '+row['metric']+' | '+str(row['n'])+' | '+format(row['mean'],'.6f')+' | '+str(row['sample_std'])+' |')
 lines+=['','\u76f8\u540c\u79cd\u5b50\u7684best\u6d4b\u8bd5\u6b63\u786e\u7387\u5dee\uff08Muon\u2212AdamW\uff09\uff1a'+str(diffs)+'\uff1b\u5e73\u5747\u5dee\u4e3a'+format(statistics.mean(diffs)*100,'.3f')+'\u4e2a\u767e\u5206\u70b9\u3002\u8fd9\u53ea\u662f\u5f53\u524d\u6570\u636e\u3001\u6a21\u578b\u3001\u9884\u7b97\u4e0b\u7684\u63cf\u8ff0\u6027\u5dee\u5f02\uff0c\u4e0d\u8bc1\u660e\u666e\u904d\u4f18\u52a3\u3002','','## 4. \u600e\u6837\u628a\u7ed3\u679c\u4e0e\u7406\u8bba\u8fde\u8d77\u6765','','1. **\u635f\u5931\u4e0b\u964d**\u56de\u7b54\u5f53\u524d\u6709\u9650\u8bad\u7ec3\u96c6\u4e0a\u7684\u76ee\u6807\u6709\u6ca1\u6709\u6539\u5584\uff1b\u9a8c\u8bc1\u4e0e\u6d4b\u8bd5\u7ed3\u679c\u56de\u7b54\u56fa\u5b9a\u5212\u5206\u4e0a\u7684\u8868\u73b0\uff0c\u4e8c\u8005\u4e0d\u80fd\u6df7\u4e3a\u4e00\u8c08\u3002','2. **\u68af\u5ea6\u566a\u58f0**\u7684\u516b\u9898\u679a\u4e3e\u9a8c\u8bc1\u7684\u662f\u56fa\u5b9a\u53c2\u6570\u70b9\u3001\u56fa\u5b9a\u5c0f\u603b\u4f53\u7684\u65b9\u5dee\u516c\u5f0f\u3002\u8bad\u7ec3\u4e2d\u53c2\u6570\u6301\u7eed\u53d8\u5316\u4e14\u968f\u673a\u91cd\u6392\uff0c\u4e0d\u7b49\u540c\u4e8e\u6761\u4ef6\u65e0\u504fIID-SGD\u5047\u8bbe\u3002','3. **\u77e9\u9635\u65b9\u5411**\u7684\u771f\u5b9e\u66f4\u65b0\u91cd\u5efa\u9a8c\u8bc1\u4e86\u4ee3\u7801\u662f\u5426\u6267\u884c\u9884\u671f\u516c\u5f0f\uff1b\u5b83\u6ca1\u6709\u8bc1\u660e\u5b9e\u9645NS\u8fd1\u4f3cMuon\u6ee1\u8db3\u7406\u60f3\u5316\u6781\u5206\u89e3\u7684\u6536\u655b\u4e0a\u754c\u3002','4. **\u66f4\u4f4eNLL\u4e0d\u5fc5\u5bf9\u5e94\u66f4\u9ad8\u6b63\u786e\u7387**\uff1aNLL\u4f7f\u7528\u5b8c\u6574\u8bcd\u8868\u7684\u7b54\u6848\u6982\u7387\uff0c\u56db\u9009\u4e00\u6b63\u786e\u7387\u53ea\u770b\u5019\u9009\u95f4\u7684\u6392\u5e8f\u3002','5. **\u8017\u65f6\u4e0e\u663e\u5b58**\u6765\u81ea\u672c\u673a3060\u5355\u6b21\u8bad\u7ec3\uff1b\u8bad\u7ec3\u8ba1\u65f6\u4e0d\u542b\u9a8c\u8bc1\u4e0e\u5b58\u76d8\u7684\u5168\u90e8\u65f6\u95f4\uff0c\u5cf0\u503c\u662fPyTorch\u5df2\u5206\u914d\u5185\u5b58\uff0c\u4e0d\u80fd\u5f53\u6574\u5361\u5360\u7528\u3002','','## 5. \u5bf9\u7167\u9605\u8bfb\u4e0e\u53ef\u590d\u6838\u8bc1\u636e','','[\u9010\u6b65\u7406\u8bba\u4e0e\u771f\u5b9e\u6570\u5b57](2026_11_\u6982\u7387\u4f18\u5316\u7406\u8bba\u4e0eQA\u9010\u6b65\u5206\u6790.md)\uff1b[\u5b9e\u9a8c\u6c47\u603bCSV](../results/2026_10_\u5b9e\u9a8c\u6c47\u603b.csv)\uff1b[\u8bad\u7ec3\u66f2\u7ebf](../results/2026_10_train_nll.png)\uff1b[\u9a8c\u8bc1\u66f2\u7ebf](../results/2026_10_validation_nll.png)\u3002\u5404\u8fd0\u884c\u76ee\u5f55\u4fdd\u7559config\u3001\u53c2\u6570\u5206\u7ec4\u3001\u6bcf\u6b65\u65e5\u5fd7\u3001best/last\u6a21\u578b\u4e0e\u6bcf\u9898\u9884\u6d4b\u3002','','\u6b63\u5f0f\u62a5\u544a\u5e94\u5728\u8fd9\u4e9b\u7ed3\u679c\u57fa\u7840\u4e0a\u4eba\u5de5\u5ba1\u9605\u4e3b\u5f20\u548c\u5c40\u9650\uff0c\u5e76\u8f6c\u6362\u4e3aLaTeX PDF\uff1b\u672c\u7a0b\u5e8f\u4e0d\u4f1a\u4ee3\u4e3a\u63d0\u4ea4Canvas\u3002']
 (project/'docs/2026_11_\u5b8c\u6574\u8bad\u7ec3\u7ed3\u679c\u4e0e\u7efc\u5408\u5206\u6790.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if status_path.exists():
 old=read(status_path)
 if old.get('status') in ['running','complete']:raise SystemExit('An existing experiment state is present; refusing duplicate launch without modifying it')
try:
 update();common=['--batch-size','64','--micro-batch','2','--eval-batch-size','4','--max-length','256']
 execute('tuning',['sweep','--stage','tune']+common+['--resume'])
 execute('final_training',['sweep','--stage','final']+common+['--resume']);state['formal_training_complete']=True
 execute('heldout_test',['test-all','--confirm-test','--eval-batch-size','4']);state['test_complete']=True
 execute('comparison',['compare']);final_report();state.update(status='complete',phase='complete',finished_at=now());update()
except Exception as e:
 state.update(status='failed',error=str(e),finished_at=now());update();raise
