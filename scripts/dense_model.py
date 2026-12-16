"""Exact known-support reduction of the DUNL binomial encoder.

Only the reviewed zero-regularization, fixed-baseline, stride-one case is
implemented. This is not an unknown-onset detector or the full DUNL framework.
"""
import torch

def design(kernels, support, length):
    assert support.ndim==3 and torch.all((support==0)|(support==1))
    assert torch.all(support.sum(-1)<=1)
    onsets=support.argmax(-1)
    positions=torch.arange(length,device=kernels.device)[None,None,:]-onsets[:,:,None]
    valid=(positions>=0)&(positions<kernels.shape[-1])&(support.sum(-1)[:,:,None]>0)
    rows=kernels[None,:,:].expand(len(support),-1,-1)
    shifted=torch.gather(rows,2,positions.clamp(0,kernels.shape[-1]-1))
    return (shifted*valid).transpose(1,2)

def infer(matrix,observations,baseline,mask=None,iterations=100,alpha=.1,mode='fista'):
    if mask is None:mask=torch.ones_like(observations)
    old=torch.zeros(len(matrix),matrix.shape[-1],dtype=matrix.dtype,device=matrix.device)
    tmp=old;momentum=torch.ones(1,dtype=torch.float32,device=matrix.device)
    for _ in range(iterations):
        logits=matrix.bmm(tmp.unsqueeze(-1)).squeeze(-1)+baseline
        residual=mask*(observations-torch.sigmoid(logits))
        new=tmp+alpha*matrix.transpose(1,2).bmm(residual.unsqueeze(-1)).squeeze(-1)
        new=torch.relu(torch.abs(new))*torch.sign(new)
        if mode=='fista':
            next_momentum=(1+torch.sqrt(1+4*momentum.pow(2)))/2
            tmp=new+(momentum-1)/next_momentum*(new-old)
            momentum=next_momentum
        else:tmp=new
        old=new
    logits=matrix.bmm(old.unsqueeze(-1)).squeeze(-1)+baseline
    return old,logits
