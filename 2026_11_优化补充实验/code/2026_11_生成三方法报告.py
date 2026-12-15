# -*- coding: utf-8 -*-
from pathlib import Path
import json,statistics,csv
from datetime import datetime,timezone,timedelta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(json.loads((ROOT/'2026_11_补充实验协议.json').read_text(encoding='utf-8'))['source_project'])
if not SOURCE.is_absolute(): SOURCE=(ROOT/SOURCE).resolve()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
rows=[]
for method,base in [('adamw',SOURCE),('muon',SOURCE),('sgd',ROOT)]:
 for seed in (17,29,43):
    folder=base/'results'/f'final_{method}_seed{seed}'
    if not (folder/'summary.json').exists():continue
    s=read(folder/'summary.json');c=read(folder/'config.json')
    assert s['status']=='complete' and s['steps']==390 and c['epochs']==5
    row=dict(method=method,seed=seed,lr=c['lr'],best_epoch=s['best_validation']['epoch'],train_seconds=s['train_seconds'],peak_allocated_gib=s['peak_memory_bytes']/2**30)
    for which in ('best','last'):
        p=folder/f'predictions_test_{which}.jsonl'
        if not p.exists():continue
        pred=[json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines()]
        ev=read(folder/f'evaluation_test_{which}.json')
        assert len(pred)==len(set(x['id'] for x in pred))==500
        acc=sum(x['predicted_label']==x['answer_label'] for x in pred)/500
        nll=statistics.mean(x['candidate_nll']['ABCD'.index(x['answer_label'])] for x in pred)
        assert abs(acc-ev['accuracy'])<1e-12 and abs(nll-ev['answer_nll'])<1e-8
        row[which+'_accuracy']=acc;row[which+'_nll']=nll
    rows.append(row)
summary={}
for method in ('adamw','muon','sgd'):
    sub=[r for r in rows if r['method']==method and 'best_accuracy' in r and 'last_accuracy' in r]
    if not sub:continue
    summary[method]=dict(n=len(sub),metrics={key:dict(mean=statistics.mean(r[key] for r in sub),sample_sd=statistics.stdev(r[key] for r in sub) if len(sub)>1 else None) for key in ('best_accuracy','last_accuracy','best_nll','last_nll','train_seconds','peak_allocated_gib')})
complete=all(summary.get(k,{}).get('n')==3 for k in ('adamw','muon','sgd'))
out=dict(updated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),complete=complete,methods=summary,runs=rows,labels=dict(adamw='AdamW',muon='Muon + auxiliary AdamW',sgd='SGD-W + auxiliary AdamW'),retrospective_supplement=True,notes=['Shared auxiliary AdamW; hidden optimizer differs.','Best selected only using validation NLL.','Sample SD across 3 seeds is not a confidence interval.','Training time cannot be interpreted as an isolated optimizer speed benchmark across different dates.'])
(ROOT/'results/2026_11_三方法综合结果.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
with (ROOT/'results/2026_11_三方法逐种子结果.csv').open('w',newline='',encoding='utf-8-sig') as f:
    keys=['method','seed','lr','best_epoch','train_seconds','peak_allocated_gib','best_accuracy','last_accuracy','best_nll','last_nll']
    writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
lines=['# 优化作业：方法、实验结果与完成进度','', '更新：'+out['updated_at']+'。此页汇总原实验与补充实验；旧初稿的待运行占位不代表当前进度。','', '## 1. 究竟比较哪些方法','', '| 方法 | 隐藏矩阵更新 | 其余参数 | 作用 |','|---|---|---|---|','| AdamW | AdamW | AdamW，辅助学习率3e-5 | 原正式基线 |','| Muon | 动量＋5步NS矩阵变换＋解耦衰减 | 相同辅助AdamW | 原主方法 |','| SGD-W | 零动量SGD＋相同解耦衰减 | 相同辅助AdamW | 本次补充基线，隔离隐藏矩阵更新方法 |','| 原始SGD受控实验 | 全变量原始SGD | 无辅助优化器 | 精确验证条件无偏SGD理论上界，不能混为QA成绩 |','', '原QA对照是Muon/AdamW；SGD此前仅在理论中出现。本次补充SGD-W，而非宣称此前已跑过SGD。','', '## 2. 统一实验条件','', 'SmolLM2-135M相同起点；OpenBookQA官方训练/验证/测试划分4,957/500/500；batch64、micro2、eval4、maxlen256，BF16，裁剪阈值1。每种方法3个学习率各训练2轮，仅按验证NLL选取；正式种子17/29/43各5轮，best按验证NLL选择。SGD-W候选学习率0.01/0.1/1.0，协议在其测试前固定。','', '原AdamW/Muon测试结果已知，因此本次属于回顾性补充比较，不宣称一个全新盲测。三方法比较的是隐藏矩阵更新；SGD-W有衰减、裁剪和辅助AdamW，不满足原始SGD定理的全部前提。','', '## 3. QA最终结果','', '| 方法 | 完整测试种子数 | best正确率 | best NLL | last NLL |','|---|---:|---:|---:|---:|']
for method in ('adamw','muon','sgd'):
    x=summary.get(method)
    if not x:lines.append('| '+out['labels'][method]+' | 0/3 | 待完成 | 待完成 | 待完成 |');continue
    met=x['metrics'];acc=met['best_accuracy'];sd=acc['sample_sd']
    accstr=f"{100*acc['mean']:.2f}%"+(f" ± {100*sd:.2f}个百分点" if sd is not None else '')
    lines.append(f"| {out['labels'][method]} | {x['n']}/3 | {accstr} | {met['best_nll']['mean']:.4f} | {met['last_nll']['mean']:.4f} |")
lines+=['','均值±样本标准差，不是置信区间；所有结果已从逐题预测重算。未完成的结果不会用试跑或单种子结果补齐。','', '## 4. 理论验证进度','', '- 精确极方向二次目标：原100步单步界通过；平均梯度核范数23.444664≤56.083516，2026-11-27 CPU复核通过。','- 原始SGD随机二次目标：本次17个配置的单步期望界和求和界全部通过。b=8、T=400、η=0.1时，精确左侧0.130557844≤上界0.2625；4,096条独立随机轨迹均值0.130583892。','- 实际QA训练的完整收敛界：尚未验证。以上定理都不能直接移植给随机重排＋裁剪＋动量/NS＋辅助AdamW的实际训练。','', '[SGD理论实验与证明](2026_11_SGD理论界实验说明.md) · [SGD数值图](results/2026_11_SGD理论界验证.png) · [理论界完整数据](results/2026_11_SGD理论界验证.json)','', '## 5. 当前完成状态','', ('QA补充实验已全部完成，三方法各3个种子的best/last均已重算核验。' if complete else 'SGD-W QA补充实验尚未全部完成；以实时进度页为准，不将排队或运行中记为完成。'), '', '实验完成不等于整份作业交付完成。原初稿仍需整合最新实验和理论边界，生成LaTeX PDF，整理教师可访问代码链接，并核验Canvas提交；原PPT第2页截止2026-12-30 24:00。','', '## 6. 证据与入口','', '[实时进度](2026_11_补充实验进度.html) · [固定协议](2026_11_补充实验协议.json) · [三方法机器汇总](results/2026_11_三方法综合结果.json) · [逐种子CSV](results/2026_11_三方法逐种子结果.csv) · [原始两方法结果](../2026_10_Muon知识QA优化大作业/docs/2026_11_完整训练结果与综合分析.md)']
# The original project is a sibling of the workspace, so the last link needs two parent levels.
lines[-1]=lines[-1].replace('../2026_10_Muon','../../2026_10_Muon')
(ROOT/'2026_11_三方法实验与进度总说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if complete:
    # Loss summaries use online batch losses weighted by example counts; validation is full split.
    colors={'adamw':'#467fa7','muon':'#dc8b35','sgd':'#319b7a'}
    history={}
    for method,base in [('adamw',SOURCE),('muon',SOURCE),('sgd',ROOT)]:
        histories=[]
        for seed in (17,29,43):
            f=base/'results'/f'final_{method}_seed{seed}'/'metrics.jsonl'
            events=[json.loads(x) for x in f.read_text(encoding='utf-8-sig').splitlines()]
            train=[e for e in events if e['event']=='train'];val=[e for e in events if e['event']=='validation']
            sums={};counts={};prev=0
            for e in train:
                b=e['examples_seen']-prev;prev=e['examples_seen'];ep=e['epoch']
                sums[ep]=sums.get(ep,0)+b*e['answer_nll'];counts[ep]=counts.get(ep,0)+b
            histories.append(dict(train=[sums[e]/counts[e] for e in (1,2,3,4,5)],validation=[v['answer_nll'] for v in val],clipped_fraction=sum(e['grad_norm_before_clip']>1 for e in train)/len(train)))
        history[method]=histories
    (ROOT/'results/2026_11_三方法Loss与裁剪.json').write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for method in ('adamw','muon','sgd'):
        for axis,key in zip(axes,('train','validation')):
            avg=[statistics.mean(s[key][i] for s in history[method]) for i in range(5)]
            sd=[statistics.stdev(s[key][i] for s in history[method]) for i in range(5)]
            axis.plot(range(1,6),avg,'o-',color=colors[method],label=out['labels'][method])
            axis.fill_between(range(1,6),[max(1e-6,m-s) for m,s in zip(avg,sd)],[m+s for m,s in zip(avg,sd)],color=colors[method],alpha=.12)
            axis.set_xlabel('Epoch');axis.set_xticks(range(1,6));axis.spines[['top','right']].set_visible(False)
    axes[0].set(yscale='log',ylabel='Online answer NLL (weighted by examples)',title='Training fit')
    axes[1].set(ylabel='Full validation answer NLL',title='Validation and overfitting')
    axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    fig.savefig(ROOT/'results/2026_11_三方法Loss对照.png',dpi=180);fig.savefig(ROOT/'results/2026_11_三方法Loss对照.pdf');plt.close(fig)
    labels=['AdamW','Muon + aux AdamW','SGD-W + aux AdamW'];keys=['adamw','muon','sgd']
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for axis,metric,title in [(ax[0],'best_accuracy','Test accuracy (validation-selected checkpoint)'),(ax[1],'best_nll','Test answer NLL (validation-selected checkpoint)')]:
        mean=[summary[k]['metrics'][metric]['mean'] for k in keys];sd=[summary[k]['metrics'][metric]['sample_sd'] for k in keys]
        if metric=='best_accuracy':mean=[100*x for x in mean];sd=[100*x for x in sd]
        axis.bar(labels,mean,yerr=sd,capsize=4,color=['#6f9ec4','#e69b50','#68b59a'])
        axis.set_title(title,fontsize=10);axis.tick_params(axis='x',labelsize=8);axis.spines[['top','right']].set_visible(False)
        for i,k in enumerate(keys):
            pts=[r[metric]*(100 if metric=='best_accuracy' else 1) for r in rows if r['method']==k]
            axis.scatter([i-.08,i,i+.08],pts,c='#213047',s=15,zorder=3)
    ax[0].set_ylabel('Accuracy (%)');ax[1].set_ylabel('NLL')
    fig.savefig(ROOT/'results/2026_11_三方法测试对照.png',dpi=180);fig.savefig(ROOT/'results/2026_11_三方法测试对照.pdf');plt.close(fig)
print(json.dumps(dict(complete=complete,tested_seeds={k:v['n'] for k,v in summary.items()})))
