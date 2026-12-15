"""Teacher forcing on raw Pile tokens and detached, simultaneous estimator updates."""
import torch
from torch.nn import functional as F

from experiments.posteriorbench_gap.model import random_subset, clip_unit_norm
from .model import teacher_examples


def step(subject,model,lm_opt,est_opt,tokens,peers,rng):
    lm_opt.zero_grad(set_to_none=True)
    est_opt.zero_grad(set_to_none=True)
    x = tokens[:,:-1]
    with torch.autocast(tokens.device.type,dtype=torch.bfloat16,enabled=tokens.is_cuda):
        logits,tape = subject(x)
        winners = logits.detach().argmax(-1)
        lm_ce = F.cross_entropy(logits.flatten(0,1),tokens[:,1:].reshape(-1))
    lm_ce.backward()
    del logits
    # The only communication is the detached residual and a discrete label.
    ids,tape,keep = teacher_examples(x,winners,tape)
    if not len(ids):
        raise RuntimeError("No safe teacher trajectories in this batch")
    if tape.requires_grad or ids.requires_grad or tape.grad_fn is not None:
        raise RuntimeError("Unexpected gradient path from estimator to subject")
    hidden = random_subset(len(ids),ids.size(1),rng).to(ids.device)
    with torch.autocast(tokens.device.type,dtype=torch.bfloat16,enabled=tokens.is_cuda):
        est_ce,losses,c = model.objective(ids,hidden,tape,peers[keep])
    est_ce.backward()
    g1 = clip_unit_norm(subject)
    g2 = clip_unit_norm(model)
    if not torch.isfinite(lm_ce.detach()+est_ce.detach()):
        raise ArithmeticError("Nonfinite training loss")
    lm_opt.step()
    est_opt.step()
    y = (c%2==1)
    return torch.stack([lm_ce.detach(),est_ce.detach(),g1,g2,losses[y].sum(),
                        y.sum(),losses[~y].sum(),(~y).sum(),(~keep).sum()]).double()
