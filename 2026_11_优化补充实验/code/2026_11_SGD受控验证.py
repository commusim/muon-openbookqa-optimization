# -*- coding: utf-8 -*-
"""Exact expectation recursion + independent Monte Carlo for raw SGD bounds, CPU only."""
from pathlib import Path
import json, math, csv
from datetime import datetime,timezone,timedelta
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
H=np.array([.5,1.,2.,4.],dtype=np.float64)
x0=np.array([2.,-1.,1.5,-.5],dtype=np.float64)
d=len(H); L=float(H.max()); sigma2=1.; Cdiag=np.ones(d)/d
F0=float(.5*np.sum(H*x0*x0)); fstar=0.
# The finite population has 2d equally likely linear noises: +e_j and -e_j.
# f_i(x)=0.5*x^T H x + v_i^T x; population mean F(x)=0.5*x^T H x.
# Sampling each mini-batch iid with replacement gives unbiased noise, trace(C)=1.
def exact(etas,b,label):
    etas=np.asarray(etas,dtype=np.float64)
    assert np.all(etas>0) and np.max(etas)<=1/L+1e-14
    m=x0.copy(); v=np.zeros(d); rows=[]
    for t,eta in enumerate(etas):
        eg2=float(np.sum(H*H*(m*m+v)))
        ef=float(.5*np.sum(H*(m*m+v)))
        a=1-eta*H
        mn=a*m; vn=a*a*v+eta*eta*Cdiag/b
        nextf=float(.5*np.sum(H*(mn*mn+vn)))
        oneupper=ef-eta*eg2+.5*L*eta*eta*(eg2+sigma2/b)
        assert nextf<=oneupper+1e-12
        rows.append(dict(step=t+1,eta=float(eta),expected_loss_before=ef,expected_gradient_norm_squared=eg2,expected_loss_after=nextf,one_step_upper=oneupper))
        m,v=mn,vn
    q=float(sum(r['eta']*r['expected_gradient_norm_squared'] for r in rows)/etas.sum())
    bound=float((2*(F0-fstar)+L*sigma2/b*np.sum(etas*etas))/etas.sum())
    assert q<=bound+1e-12
    return dict(label=label,batch=b,T=len(etas),sum_eta=float(etas.sum()),stationarity_lhs=q,stationarity_upper=bound,ratio=q/bound,all_expected_one_step_bounds_hold=True,rows=rows)
cases=[]
for b in (1,8,32):
    for T in (100,400,1600): cases.append(exact(np.full(T,.1),b,f'constant_b{b}_T{T}'))
for b in (1,8,32):
    T=390;warmup=math.ceil(.05*T)
    etas=[.1*((t+1)/warmup if t<warmup else .5*(1+math.cos(math.pi*(t-warmup)/(T-warmup)))) for t in range(T)]
    cases.append(exact(etas,b,f'warmup_cosine_b{b}'))
rate=[]
for T in (400,800,1600,3200,6400):
    eta=math.sqrt(2*F0*8/(L*sigma2*T))
    row=exact(np.full(T,eta),8,f'balanced_T{T}')
    cases.append(row);rate.append(row)
# Monte Carlo: each sample is a fresh SGD trajectory; it is not a pathwise theorem.
rng=np.random.default_rng(20261127);R=4096;b=8;T=400;eta=.1
x=np.tile(x0,(R,1));totals=np.zeros(R);loss_curve=[]
for t in range(T):
    totals+=np.sum((x*H)**2,axis=1)
    indices=rng.integers(0,2*d,size=(R,b))
    noise=np.zeros_like(x)
    for j in range(d): noise[:,j]=((indices==j).sum(1)-(indices==j+d).sum(1))/b
    x-=eta*(x*H+noise)
    loss_curve.append(float(np.mean(.5*np.sum(H*x*x,axis=1))))
path_averages=totals/T;mc_mean=float(path_averages.mean());mc_se=float(path_averages.std(ddof=1)/math.sqrt(R))
reference=next(c for c in cases if c['label']=='constant_b8_T400')
mc=dict(seed=20261127,independent_trajectories=R,batch=b,T=T,eta=eta,measured_average_gradient_squared=mc_mean,standard_error=mc_se,exact_expectation=reference['stationarity_lhs'],absolute_difference=abs(mc_mean-reference['stationarity_lhs']),theoretical_expectation_upper=reference['stationarity_upper'],note='Bound is on expectation, not on every sample trajectory. Monte Carlo is only a numerical cross-check.')
summary=dict(updated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),experiment='controlled iid raw SGD on finite-sum quadratic with additive bounded noise',device='CPU float64',H_diagonal=H.tolist(),x0=x0.tolist(),N=2*d,L=L,sigma_squared=sigma2,F0=F0,Fstar=fstar,gradient_noise_covariance_diagonal=Cdiag.tolist(),sampling='independent uniform sampling with replacement for each mini-batch and step',algorithm='x_next=x-eta*(H*x+mean(v_i)); no momentum, clipping, decay, NS, or AdamW',bound='sum eta E||grad F||^2 / sum eta <= (2 Delta + L sigma^2 sum eta^2 / b)/sum eta',number_of_configurations=len(cases),all_expectation_bounds_hold=True,cases=cases,monte_carlo=mc,scope='Controlled raw SGD only; not a convergence certificate for QA or practical Muon.',reference='Ghadimi and Lan, 2013, arXiv:1309.5549; elementary smoothness proof specialized and independently derived for this experiment.')
(OUT/'2026_11_SGD理论界验证.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
with (OUT/'2026_11_SGD理论界汇总.csv').open('w',newline='',encoding='utf-8-sig') as f:
    keys=['label','batch','T','sum_eta','stationarity_lhs','stationarity_upper','ratio']
    writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows({k:c[k] for k in keys} for c in cases)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
for b in (1,8,32):
    c=next(c for c in cases if c['label']==f'constant_b{b}_T400')
    axes[0].semilogy([r['step'] for r in c['rows']],[r['expected_loss_after'] for r in c['rows']],label=f'b={b}')
axes[0].set(xlabel='SGD steps',ylabel='Exact expected training objective',title='A  Noise floor changes with batch size');axes[0].legend()
axes[1].loglog([c['T'] for c in rate],[c['stationarity_lhs'] for c in rate],'o-',label='Exact expectation')
axes[1].loglog([c['T'] for c in rate],[c['stationarity_upper'] for c in rate],'s--',label='Theoretical upper bound')
axes[1].set(xlabel='Horizon T',ylabel='Average squared gradient norm',title='B  Horizon-dependent constant step');axes[1].legend()
axes[2].hist(path_averages,bins=35,color='#9ac5dc',edgecolor='white',label='4,096 trajectories')
axes[2].axvline(reference['stationarity_lhs'],color='#c64640',label='Exact expectation')
axes[2].axvline(mc_mean,color='#263c75',ls='--',label='Monte Carlo mean')
axes[2].set(xlabel='Trajectory average squared gradient norm',ylabel='Count',title='C  Sampling check (b=8, T=400)');axes[2].legend(fontsize=8)
fig.savefig(OUT/'2026_11_SGD理论界验证.png',dpi=180);fig.savefig(OUT/'2026_11_SGD理论界验证.pdf');plt.close(fig)
print(json.dumps(dict(configurations=len(cases),all_bounds_hold=True,example={k:v for k,v in reference.items() if k!='rows'},monte_carlo=mc),ensure_ascii=False,indent=2))
