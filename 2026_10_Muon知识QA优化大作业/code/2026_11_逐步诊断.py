# -*- coding: utf-8 -*-
"""Real-QA numerical diagnostics; not a performance benchmark or a formal theorem test on the network."""
import argparse,importlib.util,json,math,random,itertools,time
from pathlib import Path
import torch,numpy as np
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
spec=importlib.util.spec_from_file_location('qa_runner',args.project/'code/2026_10_\u5b9e\u9a8c.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
r.ROOT=args.project;torch.set_num_threads(4);device=torch.device('cuda');r.seed_all(17)
model,tok=r.load_model(args.project/'models/SmolLM2-135M',device);name='model.layers.0.self_attn.k_proj.weight';target=dict(model.named_parameters())[name]
raw=r.read_rows('train');indices=random.Random(17).sample(range(len(raw)),8);rows=[r.encode(raw[i],tok,256) for i in indices]
model.eval();gradients=[];case=None
for j,row in enumerate(rows):
 ids,mask,labels=r.collate([r.sequence(row,row['gold'])],tok.pad_token_id,device)
 logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
 sums,counts=r.per_sequence_nll(logits,labels);loss=sums.sum()/counts.sum()
 g=torch.autograd.grad(loss,target)[0];gradients.append(g.detach().double().cpu())
 if j==0:
  v=logits[0,len(row['prefix'])-1,:].float();probs=v.softmax(-1);candidate_ids=[x[0] for x in row['candidates']]
  cand=probs[candidate_ids];mass=float(cand.sum());gold=row['gold'];gold_id=candidate_ids[gold]
  case=dict(source_split='train',source_index=indices[0],id=row['id'],question=raw[indices[0]]['question'],choices=raw[indices[0]]['choices'],answer_label=r.LABELS[gold],candidate_token_ids=dict(zip(r.LABELS,candidate_ids)),candidate_probabilities_full_vocabulary=dict(zip(r.LABELS,[float(x) for x in cand])),sum_candidate_probability=mass,conditional_probabilities_within_ABCD=dict(zip(r.LABELS,[float(x/mass) for x in cand])),gold_probability=float(probs[gold_id]),answer_nll=float(loss),minus_log_gold_probability=-math.log(float(probs[gold_id])),gold_logit_derivative=float(probs[gold_id])-1,other_candidate_logit_derivatives={r.LABELS[k]:float(cand[k]) for k in range(4) if k!=gold},parameter_name=name,parameter_shape=list(target.shape),individual_gradient_frobenius=float(g.norm()),precision='FP32 forward/backward; actual input and official training label')
 del logits,loss,sums,g
stack=torch.stack(gradients);mean=stack.mean(0);sigma2=float(((stack-mean)**2).sum((1,2)).mean())
with_replacement=torch.stack([(stack[i]+stack[j])/2 for i in range(8) for j in range(8)])
without_replacement=torch.stack([(stack[i]+stack[j])/2 for i,j in itertools.combinations(range(8),2)])
vr=float(((with_replacement-mean)**2).sum((1,2)).mean());vn=float(((without_replacement-mean)**2).sum((1,2)).mean())
assert torch.allclose(with_replacement.mean(0),mean,atol=1e-12,rtol=1e-10)
assert torch.allclose(without_replacement.mean(0),mean,atol=1e-12,rtol=1e-10)
assert abs(vr-sigma2/2)<max(1e-16,sigma2*1e-10)
assert abs(vn-sigma2*(8-2)/(2*7))<max(1e-16,sigma2*1e-10)
variance=dict(kind='exact_enumeration_on_8_real_training_questions_at_fixed_initial_weights',parameter_name=name,source_indices=indices,ids=[x['id'] for x in rows],N=8,batch_size=2,sigma_squared=sigma2,with_replacement_batches=64,without_replacement_batches=28,with_replacement_variance=vr,with_replacement_theory=sigma2/2,without_replacement_variance=vn,without_replacement_theory=sigma2*6/14,with_replacement_mean_error_fro=float((with_replacement.mean(0)-mean).norm()),without_replacement_mean_error_fro=float((without_replacement.mean(0)-mean).norm()),remaining_after_first_draw_mean_shift_fro=float((stack[1:].mean(0)-mean).norm()),claims='finite 8-question population only; not full-data variance or a convergence proof')
np.savez_compressed(args.output/'2026_11_\u516b\u9898\u68af\u5ea6.npz',gradients=stack.numpy(),mean_gradient=mean.numpy(),indices=indices)
r.dump(args.output/'2026_11_\u771f\u5b9eQA\u6982\u7387\u6848\u4f8b.json',case);r.dump(args.output/'2026_11_\u968f\u673a\u68af\u5ea6\u65b9\u5dee\u9a8c\u8bc1.json',variance)
del model,target,stack,mean,with_replacement,without_replacement,gradients;torch.cuda.empty_cache()
all_traces=[]
for method in ['adamw','muon']:
 r.seed_all(17);model,tok=r.load_model(args.project/'models/SmolLM2-135M',device);param=dict(model.named_parameters())[name]
 opts,_=r.make_optimizers(model,method,3e-5 if method=='adamw' else 1e-3,3e-5)
 train=[r.encode(x,tok,256) for x in raw[:192]];order=list(range(192));random.Random(17).shuffle(order)
 for step in range(3):
  factor=1.0 if step<2 else 0.5
  for opt in opts:
   opt.zero_grad(set_to_none=True)
   for group in opt.param_groups:group['lr']=group['base_lr']*factor
  before=param.detach().clone();batch=[train[i] for i in order[step*64:(step+1)*64]];denom=sum(len(x['candidates'][x['gold']]) for x in batch);value=0.0
  model.train()
  for i in range(0,len(batch),2):
   ids,mask,labels=r.collate([r.sequence(x,x['gold']) for x in batch[i:i+2]],tok.pad_token_id,device)
   with r.autocast(device,'bf16'):
    sums,counts=r.per_sequence_nll(model(input_ids=ids,attention_mask=mask,use_cache=False).logits,labels);loss=sums.sum()/denom
   loss.backward();value+=float(loss.detach())
  rawgrad=param.grad.detach().clone();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True);g=param.grad.detach().clone()
  opt=opts[0];group=next(gr for gr in opt.param_groups if any(x is param for x in gr['params']));state=opt.state.get(param,{})
  lr=group['lr'];wd=group['weight_decay'];diagnostic={}
  if method=='muon':
   prev=state.get('momentum',torch.zeros_like(param)).detach().clone();momentum=torch.lerp(prev,g,0.05);h=torch.lerp(g,momentum,0.95)
   x=h.to(torch.bfloat16);trans=x.shape[0]>x.shape[1]
   if trans:x=x.T
   x=x/(x.norm()+1e-7)
   for _ in range(5):
    a=x@x.T;b=-4.7750*a+2.0315*(a@a);x=3.4445*x+b@x
   if trans:x=x.T
   scale=math.sqrt(max(1,param.shape[0]/param.shape[1]));direction=x.float()*scale
   expected=before*(1-lr*wd)-lr*direction
   u,s,vh=torch.linalg.svd(h.detach().double().cpu(),full_matrices=False);polar=u@vh
   q=x.detach().double().cpu();err=float((q-polar).norm());G=g.detach().double().cpu()
   diagnostic=dict(momentum_beta=0.95,momentum_norm=float(momentum.norm()),nesterov_direction_norm=float(h.norm()),ns_direction_frobenius=float(x.float().norm()),ns_direction_spectral=float(torch.linalg.matrix_norm(q,ord=2)),exact_polar_frobenius=float(polar.norm()),ns_vs_exact_polar_frobenius=err,gradient_ns_inner_product=float((G*q).sum()),gradient_polar_inner_product=float((G*polar).sum()),shape_scale=scale,first_step_h_over_g=0.0975 if step==0 else None,interpretation='quintic 5-step NS is a practical direction, not exact polar or a certified vanishing-error approximation')
   arrays=dict(weight_before=before.cpu().numpy(),raw_gradient=rawgrad.cpu().numpy(),clipped_gradient=g.cpu().numpy(),previous_momentum=prev.cpu().numpy(),momentum=momentum.cpu().numpy(),nesterov_direction=h.cpu().numpy(),update_direction=direction.cpu().numpy())
  else:
   m0=state.get('exp_avg',torch.zeros_like(param)).detach().clone();v0=state.get('exp_avg_sq',torch.zeros_like(param)).detach().clone();beta1,beta2=group['betas'];m=beta1*m0+(1-beta1)*g;v=beta2*v0+(1-beta2)*g.square();mhat=m/(1-beta1**(step+1));vhat=v/(1-beta2**(step+1));direction=mhat/(vhat.sqrt()+group['eps']);expected=before*(1-lr*wd)-lr*direction
   diagnostic=dict(beta1=beta1,beta2=beta2,epsilon=group['eps'],first_moment_norm=float(m.norm()),second_moment_norm=float(v.norm()),update_direction_norm=float(direction.norm()))
   arrays=dict(weight_before=before.cpu().numpy(),raw_gradient=rawgrad.cpu().numpy(),clipped_gradient=g.cpu().numpy(),first_moment=m.cpu().numpy(),second_moment=v.cpu().numpy(),update_direction=direction.cpu().numpy())
  for opt in opts:opt.step()
  delta=param.detach()-before;error=param.detach()-expected
  entry=dict(optimizer=method,step=step+1,parameter_name=name,shape=list(param.shape),training_ids=[x['id'] for x in batch],batch_size=64,micro_batch=2,learning_rate=lr,weight_decay=wd,answer_nll=value,global_gradient_norm_before_clip=float(norm),clip_coefficient=min(1.0,1.0/(float(norm)+1e-6)),raw_block_gradient_norm=float(rawgrad.norm()),clipped_block_gradient_norm=float(g.norm()),actual_update_norm=float(delta.norm()),formula_reconstruction_max_abs_error=float(error.abs().max()),formula_reconstruction_fro_error=float(error.norm()),gradient_times_update=float((g*delta).sum()),raw_gradient_slice=rawgrad[:4,:4].tolist(),actual_weight_delta_slice=delta[:4,:4].tolist(),**diagnostic)
  assert entry['formula_reconstruction_max_abs_error']<2e-6,entry
  arrays.update(weight_after=param.detach().cpu().numpy(),formula_expected_after=expected.cpu().numpy())
  np.savez_compressed(args.output/('2026_11_'+method+'_step'+str(step+1)+'.npz'),**arrays)
  all_traces.append(entry);r.dump(args.output/'2026_11_\u9010\u6b65\u66f4\u65b0\u8ba1\u7b97.json',all_traces)
  print(method,'step',step+1,'formula error',entry['formula_reconstruction_max_abs_error'],flush=True)
 del model,param,opts;torch.cuda.empty_cache()
r.dump(args.output/'2026_11_\u8bca\u65ad\u7ed3\u8bba.json',dict(recorded_at=r.now(),status='passed',real_model_used=True,train_only=True,test_scored=False,variance_enumeration_passed=True,actual_update_reconstruction_passed=True,steps_per_optimizer=3,formal_training_completed=False,limitations=['8-question fixed-point variance, not full-data variance','single chosen block for parameter-update verification','diagnostic timings are not benchmark timings']))
print('All numerical diagnostics passed',flush=True)
