"""Synthetic checks only; never train on the real QA dataset or download weights."""
import argparse, contextlib, copy, importlib.util, io, json, tempfile
from pathlib import Path
import torch
from transformers import LlamaConfig,LlamaForCausalLM,PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('qa_runner',HERE/'2026_10_实验.py')
r=importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
PROJECT=HERE.parent

def main():
    torch.set_num_threads(1); checks=[]
    # Field filtering is critical: fact/answer must not leak into the prompt.
    source=dict(id='SYNTHETIC',question=dict(stem='toy question',choices=[dict(label=x,text='choice '+x) for x in 'ABCD']),answerKey='C',fact1='SECRET_FACT')
    row=r.normalize(source)
    assert set(row)=={'id','question','choices','answer_label'}
    assert 'SECRET_FACT' not in r.prompt(row) and 'answer_label' not in r.prompt(row)
    checks.append('facts_and_answers_not_inserted_in_prompt')
    # Answer-only loss must ignore prompt/pad, shift once, and accept multi-token labels.
    labels=torch.tensor([[-100,-100,3,-100],[-100,4,5,-100]])
    logits=torch.zeros(2,4,8)
    sums,counts=r.per_sequence_nll(logits,labels)
    assert counts.tolist()==[1,2]
    assert torch.allclose(sums,torch.tensor([1,2])*torch.log(torch.tensor(8.0)))
    checks.append('answer_only_loss_and_next_token_shift')
    # Uneven microbatches must produce the same gradients as the full batch.
    r.seed_all(9)
    cfg=LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64,tie_word_embeddings=True)
    first=LlamaForCausalLM(cfg); second=copy.deepcopy(first)
    items=[([1,7,8,3],[-100,-100,-100,3]),([1,9,4,5],[-100,-100,4,5]),([1,10,6],[-100,-100,6])]
    x,m,y=r.collate(items,0,'cpu'); denom=sum(v!=-100 for _,target in items for v in target)
    sums,_=r.per_sequence_nll(first(input_ids=x,attention_mask=m).logits,y); (sums.sum()/denom).backward()
    for part in [items[:2],items[2:]]:
        x,m,y=r.collate(part,0,'cpu'); sums,_=r.per_sequence_nll(second(input_ids=x,attention_mask=m).logits,y)
        (sums.sum()/denom).backward()
    for a,b in zip(first.parameters(),second.parameters()):
        assert torch.allclose(a.grad,b.grad,atol=2e-6,rtol=2e-5)
    checks.append('uneven_microbatch_gradient_accumulation')
    groups,records=r.group_parameters(first)
    shared=id(first.get_input_embeddings().weight)
    assert sum(id(p)==shared for group in groups.values() for p in group)==1
    assert all(id(p)!=shared for p in groups['hidden'])
    checks.append('shared_embedding_not_double_updated')
    # Actual candidate scoring must map logits to labels correctly.
    class FixedScores(torch.nn.Module):
        def forward(self,input_ids,attention_mask=None,use_cache=False):
            from types import SimpleNamespace
            out=torch.zeros(*input_ids.shape,32)
            out[:,:,22]=7.0
            return SimpleNamespace(logits=out)
    synthetic=[dict(id='SYNTHETIC_SCORING',prefix=[1,8],candidates=[[20],[21],[22],[23]],gold=2)]
    metrics,preds=r.evaluate_model(FixedScores(),synthetic,0,'cpu','fp32')
    assert preds[0]['predicted_label']=='C' and metrics['accuracy']==1.0
    checks.append('four_candidate_scoring_label_mapping')
    original=r.ROOT
    with tempfile.TemporaryDirectory(prefix='qa_synthetic_') as temp:
        root=Path(temp); r.ROOT=root
        try:
            # Build a tiny LOCAL random model/tokenizer: no remote assets and no true questions.
            vocab={'[UNK]':0,'[PAD]':1,'[EOS]':2,'A':3,'B':4,'C':5,'D':6,
                   'Question':7,':':8,'Answer':9,'.':10,'toy':11,'choice':12}
            backend=Tokenizer(WordLevel(vocab=vocab,unk_token='[UNK]')); backend.pre_tokenizer=Whitespace()
            tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]')
            model=root/'local_toy_model'; model.mkdir(); first.save_pretrained(model,safe_serialization=True); tok.save_pretrained(model)
            (root/'data').mkdir()
            for split,n in [('train',4),('validation',2)]:
                examples=[dict(row,id='SYNTHETIC_'+split+'_'+str(i),answer_label='ABCD'[i%4]) for i in range(n)]
                r.path_for(split).write_text(''.join(json.dumps(x)+'\n' for x in examples),encoding='utf-8')
            for method in ['adamw','muon']:
                args=argparse.Namespace(command='train',model=str(model),cpu=True,micro_batch=2,batch_size=3,
                    eval_batch_size=8,max_length=64,aux_lr=3e-4,optimizer=method,run_name='synthetic_'+method,
                    lr=1e-3,seed=3,epochs=1,phase='final',train_limit=None,eval_limit=None,max_steps=None)
                with contextlib.redirect_stdout(io.StringIO()):
                    summary=r.train(args)
                    r.evaluate_run(argparse.Namespace(run_name=args.run_name,split='validation',checkpoint='both',confirm_test=False,cpu=True,eval_batch_size=8))
                assert summary['steps']==2
                assert (root/'results'/args.run_name/'best/model.safetensors').exists()
                assert (root/'results'/args.run_name/'evaluation_validation_last.json').exists()
                try: r.train(args)
                except FileExistsError: pass
                else: raise AssertionError('Overwrite protection failed')
            checks.extend(['both_optimizers_train_save_reload_on_synthetic_data','existing_runs_not_overwritten'])
            try:
                r.evaluate_run(argparse.Namespace(run_name='synthetic_adamw',split='test',checkpoint='best',confirm_test=False,cpu=True,eval_batch_size=8))
            except ValueError: pass
            else: raise AssertionError('Held-out test guard failed')
            assert not r.path_for('test').exists()
            checks.append('test_guard_blocks_unconfirmed_test_access')
            with contextlib.redirect_stdout(io.StringIO()): r.compare()
            assert (root/'results/2026_10_实验汇总.csv').exists()
            checks.append('csv_aggregation_from_synthetic_runs')
            # Synthetic selection fixtures: verify validation-only selection and resume guards.
            # These numbers are test inputs, not measured model performance.
            for method,grid in [('adamw',[1e-5,3e-5,1e-4]),('muon',[2e-4,1e-3,5e-3])]:
                for i,lr in enumerate(grid):
                    folder=root/'results'/('tune_'+method+'_'+str(i))
                    config=dict(optimizer=method,phase='tune',lr=lr,seed=0,epochs=2,
                        batch_size=64,micro_batch=2,max_length=256,aux_lr=3e-5,
                        model_path='SYNTHETIC_MODEL',model_version_record=None,
                        train_count=4957,validation_count=500,train_limit=None,eval_limit=None,max_steps=None)
                    r.dump(folder/'config.json',config)
                    r.dump(folder/'summary.json',dict(status='complete',phase='tune',lr=lr,
                        best_validation=dict(answer_nll=[3.0,1.0,2.0][i],epoch=1)))
            chosen=r.selected_lrs()
            assert chosen=={'adamw':3e-5,'muon':1e-3}
            checks.append('learning_rate_selection_uses_validation_only')
            # No model loading is needed: all six matching runs should be safely skipped.
            sweep_args=argparse.Namespace(command='sweep',model=None,cpu=True,micro_batch=2,batch_size=64,
                eval_batch_size=16,max_length=256,aux_lr=3e-5,stage='tune',resume=True)
            with contextlib.redirect_stdout(io.StringIO()): r.sweep(sweep_args)
            checks.append('resume_skips_only_complete_matching_runs')
            changed=root/'results/tune_muon_2/config.json'; c=r.read_json(changed)
            c['aux_lr']=1e-2; r.dump(changed,c)
            try: r.selected_lrs()
            except ValueError: pass
            else: raise AssertionError('Inconsistent tuning protocols were accepted')
            checks.append('inconsistent_tuning_settings_rejected')

        finally:
            r.ROOT=original
    report=dict(recorded_at=r.now(),status='passed',kind='synthetic_code_validation_only',
        real_qa_training_run=False,official_model_loaded=False,checks=checks,
        torch=torch.__version__,note='Toy checkpoints and synthetic datasets were temporary and removed; no benchmark accuracy is reported.')
    r.dump(PROJECT/'results/2026_10_代码验证.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
