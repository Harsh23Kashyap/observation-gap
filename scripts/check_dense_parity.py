"""Unscored authored-fixture parity against the pinned author encoder."""
import importlib.util
import json
from pathlib import Path
import torch
from dense_model import design,infer
P=Path(__file__).resolve().parents[1]
torch.set_default_dtype(torch.float64);torch.set_num_threads(2);torch.manual_seed(123)
spec=importlib.util.spec_from_file_location('reviewed_dunl',P/'sources/author/dunl/model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
support=torch.zeros(12,3,101)
for b in range(12):
    if b%2:support[b,0,39]=1
    support[b,1:,99 if b%2 else 39]=1
observations=torch.rand(12,124)*.12;baseline=torch.ones(12,1)*-4.7
initial=torch.nn.functional.normalize(torch.randn(3,24).abs(),dim=-1)
rows=[]
for mode in ['ista','fista']:
    params={'unrolling_num':100,'kernel_num':3,'kernel_length':24,'unrolling_mode':mode,'code_sparse_regularization':0.,'code_sparse_regularization_decay':1.,'code_nonneg':False,'code_q_regularization':False,'code_topk':False,'est_baseline_activity':False,'model_distribution':'binomial','unrolling_alpha':.1}
    original=module.DUNL1D(params,H=initial[:,None,:].clone())
    fullcode,a=original.encode(observations[:,None,:],baseline[:,None,:],support)
    full_logits=original.decode(fullcode,a)[:,0,:]
    dense_kernel=initial.clone().requires_grad_();mat=design(dense_kernel,support,124);amplitude,dense_logits=infer(mat,observations,baseline,mode=mode)
    loss_original=torch.nn.functional.binary_cross_entropy_with_logits(full_logits,observations);loss_dense=torch.nn.functional.binary_cross_entropy_with_logits(dense_logits,observations)
    loss_original.backward();loss_dense.backward()
    error=float((full_logits-dense_logits).abs().max().detach());gradient=float((original.H.grad[:,0,:]-dense_kernel.grad).abs().max())
    assert error<1e-10 and gradient<1e-10,(mode,error,gradient)
    rows.append({'mode':mode,'max_logit_difference':error,'max_kernel_gradient_difference':gradient,'tolerance':1e-10})
(P/'DENSE_PARITY.json').write_text(json.dumps({'passed':True,'authored_trials':12,'natural_trial_scores':0,'iterations':100,'rows':rows,'scope':'Fixed event support with at most one occurrence per channel, fixed baseline, signed amplitudes, zero sparse penalty, no group/Q/top-k, stride1. Forward and training gradient match only in this reviewed subcase.'},indent=2)+'\n');print(rows)
