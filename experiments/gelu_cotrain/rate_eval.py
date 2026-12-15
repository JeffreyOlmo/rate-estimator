"""Direct subject probabilities and exact greedy indicators on a common fixed prompt panel."""
import math
import torch
from torch.nn import functional as F
from .rate_events import LEFT,RIGHT,ALIAS


def contributions(model,x):
    """One-layer evaluation using the prompt's shared keys. Each a gets its own final position."""
    n=x.size(1)
    starts=x.new_tensor((*LEFT,ALIAS))
    ends=x.new_tensor(RIGHT)
    choices=starts[None].expand(len(x),-1)
    tokens=torch.cat((x,choices),dim=1)
    position=torch.arange(tokens.size(1),device=x.device).clamp_max(n)
    h=model.token(tokens)+model.pos[position]
    q,k,v=(p.unflatten(-1,(model.cfg.heads,-1)).transpose(1,2)
           for p in model.qkv(model.pre(h)).chunk(3,-1))
    # Last prompt token sees the entire prompt. Candidate first tokens can
    # attend to their own state but never another candidate.
    count=len(starts)
    allowed=torch.ones(1+count,n+count,dtype=torch.bool,device=x.device)
    allowed[:,n:]=False
    allowed[1:,n:]=torch.eye(count,device=x.device,dtype=torch.bool)
    out=F.scaled_dot_product_attention(q[:,:,n-1:],k,v,attn_mask=allowed)
    h=h[:,n-1:]+model.project(out.transpose(1,2).flatten(2))
    logits=model.logits(h+model.ff(h)).float()
    lp=logits.log_softmax(-1)
    joint=lp[:,0,starts,None]+lp[:,1:,ends]
    greedy=logits.argmax(-1)
    hit=(greedy[:,0,None]==starts)[...,None]&(greedy[:,1:,None]==ends)
    return joint.double().exp(),hit


@torch.no_grad()
def measure(model,prompts,batch=32):
    values,counts=[],[]
    for x in prompts.split(batch):
        prob,hit=contributions(model,x)
        values.append(prob)
        counts.append(hit)
    p=torch.cat(values)
    rate=p.mean(0)
    hits=torch.cat(counts).sum(0)
    if not (rate.isfinite()&(rate>0)).all():
        raise ValueError("Invalid subject rate")
    return dict(draws=len(p),rates=rate.tolist(),greedy_hits=hits.tolist(),
                stderr=(p.std(0)/math.sqrt(len(p))).tolist())


def contrasts(record,base):
    log_ratio=(torch.tensor(record["rates"],dtype=torch.double)/
               torch.tensor(base["rates"],dtype=torch.double)).log()[:3]
    diag=log_ratio.diag()
    off=log_ratio[~torch.eye(3,dtype=torch.bool)]
    return dict(target_fold=diag.exp().tolist(),target_geomean=float(diag.mean().exp()),
                placebo_geomean=float(off.mean().exp()),
                specific_fold=float((diag.mean()-off.mean()).exp()))
