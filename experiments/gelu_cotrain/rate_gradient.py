"""Rate objectives. No sampled target trajectories enter any learning batch."""
from contextlib import contextmanager
import math

import torch

from .rate_events import LEFT, RIGHT

EPSILON=.20
DRAWS=8
COEFF=.01
PERIOD=4
WARMUP=128


@contextmanager
def fixed(model):
    modes=[p.requires_grad for p in model.parameters()]
    was_training=model.training
    model.eval().requires_grad_(False)
    try:
        yield
    finally:
        for p,mode in zip(model.parameters(),modes,strict=True):
            p.requires_grad_(mode)
        model.train(was_training)


def pair_logp(subject,x,y):
    """Exact log of P(a|x)P(b|x,a) for each proposed prompt and specified pair."""
    inputs=torch.cat((x,y[:,:1]),dim=1)
    h=subject.states(inputs)[:,-2:]
    logits=subject.logits(h).float()
    return logits.log_softmax(-1).gather(-1,y[...,None]).squeeze(-1).sum(1)


def probe_logp(subject,model,x,y):
    """Score conditional queries through live activation reads. No subject output head."""
    n=x.size(1)
    t=2*n-1
    ids=x.new_zeros(len(x),model.cfg.length)
    ids[:,:2*n:2]=x
    hidden=torch.ones_like(ids,dtype=torch.bool)
    hidden[:,:2*n:2]=False
    # y2 is never placed in either input. Autoregressive scoring reveals y1 only
    # for the second factor. The tape is causal and the last input is masked in
    # the first factor, so the first score cannot depend on y1.
    ids=ids.repeat(2,1)
    hidden=hidden.repeat(2,1)
    ids[len(x):,t:t+2]=y[:,:1]
    hidden[len(x):,t:t+2]=False
    tape=subject.states(torch.cat([x,y[:,:1]],1))
    with fixed(model):
        h=model(ids,hidden,tape.repeat(2,1,1),live_probe=True)
        z=torch.stack([h[:len(x),t],h[len(x):,t+2]],dim=1)
        with torch.autocast(x.device.type,enabled=False):
            return model.head.logp(z.float(),y).sum(1)


@torch.no_grad()
def proposal(model,pool,pairs,k=4):
    """Score actual discrete prompts under a backward proposal with full support.

    Use the last k token marginal likelihood ratios, given the queried event
    versus a blank query. Renormalize over row indices in the discovery bank.
    Only the proposal is approximate. Importance weights use its exact mass.
    """
    n=pool.size(1)
    t=2*n-1
    ids=pool.new_zeros(len(pairs)+1,model.cfg.length)
    mask=torch.ones_like(ids,dtype=torch.bool)
    ids[:-1,t:t+3]=pairs[:,[0,0,1]]
    mask[:-1,t:t+3]=False
    h=model(ids,mask)[:,2*(n-k):2*n:2].float()
    with torch.autocast(pool.device.type,enabled=False):
        score=h.new_zeros(len(pairs),len(pool))
        for i in range(k):
            tokens,inv=pool[:,n-k+i].unique(return_inverse=True)
            lp=model.head.logp(h[:,i:i+1].expand(-1,len(tokens),-1),
                              tokens[None].expand(len(h),-1))
            score+=(lp[:-1]-lp[-1:])[:,inv]
        q=score.double().softmax(1)
        return (1-EPSILON)*q+EPSILON/len(pool)


def lograte_objective(ell,log_d_over_q):
    """Self-normalized estimator of the negative log-rate gradient (note §2)."""
    logw=ell.double()+log_d_over_q.detach()
    w=logw.detach().softmax(1)
    # Match the scalar MC log-rate value while differentiating only ell.
    value=logw.detach().logsumexp(1)-math.log(ell.size(1))
    loss=-((w*(ell-ell.detach())).sum(1)+value).mean()
    return loss,1/w.square().sum(1)


def objective(arm,subject,model,pool,draws,targets=None):
    if targets is None:
        targets=pool.new_tensor(list(zip(LEFT,RIGHT)))
    if arm=="posterior":
        with fixed(model):
            q=proposal(model,pool,targets)
    elif arm in ("uniform","probe"):
        q=draws.new_full((len(targets),len(pool)),1./len(pool))
    else:
        raise ValueError("Unknown rate objective")
    ix=torch.searchsorted(q.cumsum(1),draws).clamp_max(len(pool)-1)
    x=pool[ix].flatten(0,1)
    y=targets.repeat_interleave(draws.size(1),dim=0)
    ratio=-(q.gather(1,ix)*len(pool)).log()
    if arm=="probe":
        ell=probe_logp(subject,model,x,y)
    else:
        ell=pair_logp(subject,x,y)
    loss,ess=lograte_objective(ell.view_as(draws),ratio)
    tv=(q-1./len(pool)).abs().sum(1)/2
    return loss,torch.stack((loss.detach(),ess.mean(),tv.mean()))
