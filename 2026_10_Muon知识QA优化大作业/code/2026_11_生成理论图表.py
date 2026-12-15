# -*- coding: utf-8 -*-
"""Recompute reporting artifacts from recorded diagnostics, without GPU or retraining."""
import argparse,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);a=p.parse_args();d=a.project/'results/stochastic_diagnostics'
case=json.loads((d/'2026_11_\u771f\u5b9eQA\u6982\u7387\u6848\u4f8b.json').read_text(encoding='utf-8'));var=json.loads((d/'2026_11_\u968f\u673a\u68af\u5ea6\u65b9\u5dee\u9a8c\u8bc1.json').read_text(encoding='utf-8'));trace=json.loads((d/'2026_11_\u9010\u6b65\u66f4\u65b0\u8ba1\u7b97.json').read_text(encoding='utf-8'))
z=np.load(d/'2026_11_\u516b\u9898\u68af\u5ea6.npz');g=z['gradients'];mean=g.mean(0);errors=np.array([np.linalg.norm((g[i]+g[j])/2-mean) for i in range(8) for j in range(8)])
epsilon=.1
extra=dict(epsilon=epsilon,exact_probability_with_replacement=float(np.mean(errors>=epsilon)),markov_bound=min(1.,var['with_replacement_variance']/epsilon**2),steady_momentum_variance_factor=(1-.95)/(1+.95),steady_nesterov_variance_factor=(1-.95**2)**2+.95**4*(1-.95)/(1+.95))
G=np.diag([3.,1.]);W=np.diag([1.,2.]);gc=G/np.linalg.norm(G);m=.05*gc;h=.05*gc+.95*m;X=h/np.linalg.norm(h)
for _ in range(5):A=X@X.T;X=3.4445*X+(-4.7750*A+2.0315*A@A)@X
extra.update(toy_explanation='FP64 arithmetic; omit tiny epsilons in clipping/NS for hand calculation, unlike real diagnostics',toy_raw_gradient=G.tolist(),toy_clipped_gradient=gc.tolist(),toy_momentum=m.tolist(),toy_nesterov=h.tolist(),toy_ns5=X.tolist(),toy_muon_after=(W*(1-.001*.01)-.001*X).tolist(),toy_adamw_after=(W*(1-.00003*.01)-.00003*gc/(abs(gc)+1e-8)).tolist())
(d/'2026_11_\u6982\u7387\u754c\u4e0e\u4e8c\u7ef4\u7b97\u4f8b.json').write_text(json.dumps(extra,ensure_ascii=False,indent=2),encoding='utf-8')
for t in trace:
 n=d/('2026_11_'+t['optimizer']+'_step'+str(t['step'])+'.npz');data=np.load(n);err=float(np.max(abs(data['weight_after']-data['formula_expected_after'])));assert err<2e-6
labels=['A','B','C','D'];x=np.arange(4);fig,ax=plt.subplots(figsize=(7,4));ax.bar(x-.18,[case['candidate_probabilities_full_vocabulary'][k] for k in labels],width=.36,label='Full-vocabulary probability');ax.bar(x+.18,[case['conditional_probabilities_within_ABCD'][k] for k in labels],width=.36,label='Conditional on A/B/C/D');ax.set_xticks(x,labels);ax.set_ylabel('Probability');ax.set_title('Real training question 14-374; correct label D');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(d/'2026_11_\u7b54\u6848\u6982\u7387.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4));xx=np.arange(2);theory=[var['with_replacement_theory'],var['without_replacement_theory']];actual=[var['with_replacement_variance'],var['without_replacement_variance']];ax.bar(xx-.17,theory,width=.34,label='Formula');ax.bar(xx+.17,actual,width=.34,label='Exact enumeration');ax.set_xticks(xx,['With replacement (64 pairs)','Without replacement (28 subsets)']);ax.set_ylabel('Mean squared gradient error');ax.set_title('Fixed initial weights; 8 real questions; batch 2');ax.legend();fig.tight_layout();fig.savefig(d/'2026_11_\u91c7\u6837\u65b9\u5dee.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4))
for method in ['adamw','muon']:
 sub=[t for t in trace if t['optimizer']==method];ax.plot([t['step'] for t in sub],[t['formula_reconstruction_max_abs_error'] for t in sub],marker='o',label=method)
ax.set_yscale('log');ax.set_xticks([1,2,3]);ax.set_xlabel('Diagnostic update');ax.set_ylabel('Max absolute weight reconstruction error');ax.set_title('Recorded update vs independently reconstructed formula');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(d/'2026_11_\u53c2\u6570\u66f4\u65b0\u91cd\u5efa\u8bef\u5dee.png',dpi=180);plt.close(fig)
print('Recomputed probability bound, 2x2 example and 3 plots; checked 6 NPZ records.')
