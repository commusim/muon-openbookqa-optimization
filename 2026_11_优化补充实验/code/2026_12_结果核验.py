from pathlib import Path
import json,statistics,math,os
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parents[1]
src=Path(os.environ.get('MUON_SOURCE_ROOT',str(root.parent/'2026_10_Muon知识QA优化大作业'))).resolve()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
test_ids=[json.loads(x)['id'] for x in (src/'data/2026_10_test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
assert len(test_ids)==len(set(test_ids))==500
runs={}
for method,base in [('adamw',src),('muon',src),('sgd',root)]:
    for seed in (17,29,43):
        name=f'final_{method}_seed{seed}'; d=base/'results'/name
        c=read(d/'config.json'); s=read(d/'summary.json')
        assert s['status']=='complete' and c['phase']=='final' and c['test_used'] is False
        assert c['train_count']==4957 and c['validation_count']==500 and c['epochs']==5
        assert c['batch_size']==64 and c['micro_batch']==2 and c['max_length']==256 and c['aux_lr']==3e-5
        assert s['steps']==390
        for which in ('best','last'):
            ev=read(d/f'evaluation_test_{which}.json')
            preds=[json.loads(x) for x in (d/f'predictions_test_{which}.jsonl').read_text(encoding='utf-8-sig').splitlines()]
            assert len(preds)==500 and {p['id'] for p in preds}==set(test_ids)
            assert ev['split']=='test' and ev['checkpoint']==which and ev['count']==500
            acc=sum(p['predicted_label']==p['answer_label'] for p in preds)/500
            nll=statistics.mean(p['candidate_nll']['ABCD'.index(p['answer_label'])] for p in preds)
            assert abs(acc-ev['accuracy'])<1e-12 and abs(nll-ev['answer_nll'])<1e-8
            assert all(math.isfinite(v) for p in preds for v in p['candidate_nll'])
            runs[name]=dict(method=method,seed=seed,lr=c['lr'],best_epoch=s['best_validation']['epoch'],best_val_nll=s['best_validation']['answer_nll'],best_acc=read(d/'evaluation_test_best.json')['accuracy'],best_nll=read(d/'evaluation_test_best.json')['answer_nll'],last_acc=read(d/'evaluation_test_last.json')['accuracy'],last_nll=read(d/'evaluation_test_last.json')['answer_nll'])
# Check best epoch chosen on validation, not test.
for name,r in runs.items():
    base=src if r['method']!='sgd' else root
    events=[json.loads(x) for x in (base/'results'/name/'metrics.jsonl').read_text(encoding='utf-8-sig').splitlines() if json.loads(x)['event']=='validation']
    vals=[e['answer_nll'] for e in events]
    assert len(vals)==5 and abs(min(vals)-r['best_val_nll'])<1e-9
# Shared model identity
configs=[read(( (src if m!='sgd' else root)/'results'/f'final_{m}_seed{s}'/'config.json')) for m in ('adamw','muon','sgd') for s in (17,29,43)]
model_records=[c['model_version_record'] for c in configs]
assert all(x==model_records[0] for x in model_records)
assert len({c['model_path'] for c in configs})==1
# Summaries and paired differences.
methods={}
for m in ('adamw','muon','sgd'):
    sub=[r for r in runs.values() if r['method']==m]
    methods[m]={k:statistics.mean(r[k] for r in sub) for k in ('best_acc','best_nll','last_acc','last_nll')}
pairs={}
for a,b in [('muon','adamw'),('sgd','adamw'),('muon','sgd')]:
    pairs[f'{a}_minus_{b}']={seed:runs[f'final_{a}_seed{seed}']['best_acc']-runs[f'final_{b}_seed{seed}']['best_acc'] for seed in (17,29,43)}
report=dict(checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),status='passed',training_runs=9,test_evaluation_files=18,predictions_verified=9000,unique_test_questions=len(test_ids),all_predictions_complete_and_unique=True,all_metrics_recomputed=True,all_best_checkpoints_selected_by_validation=True,shared_model_and_data=True,test_used_for_selection=False,methods=methods,paired_best_accuracy_differences=pairs,note='Screen-level evidence. Three seeds only; sample SD and paired ranges are not confidence intervals. Training timings are not used for a speed ranking because supplementary runs shared the GPU with other workloads.')
(root/'results/2026_12_三方法结果核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
