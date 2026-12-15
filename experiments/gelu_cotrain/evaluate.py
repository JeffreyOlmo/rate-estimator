"""Score the changing subject on document-disjoint teacher and autonomous tasks."""
from collections import Counter

import torch
from torch.nn import functional as F

from .data import clean

DEPTH = 3
N = 1024 - DEPTH


@torch.no_grad()
def rollout(subject, prompts, depth=DEPTH, batch=32):
    """Feed each greedy prediction back into the subject, with no Pile suffix."""
    outputs = []
    for x in prompts.split(batch):
        start = x.size(1)
        for _ in range(depth):
            h = subject.states(x)
            token = subject.logits(h[:,-1]).argmax(-1,keepdim=True)
            x = torch.cat((x,token),dim=1)
        # Screen whole generated paths before returning labels or counting events.
        outputs.append(x[clean(x),start:])
    return torch.cat(outputs)


def panel(reference, labels, paths, step):
    events, scores, entropy = [], [], []
    for k in range(1,labels.size(1)+1):
        counts = Counter(map(tuple,reference[:,:k].tolist()))
        ids, index, n = torch.unique(labels[:,:k],dim=0,return_inverse=True,return_counts=True)
        idx = torch.zeros_like(n)
        idx.scatter_(0,index,torch.arange(len(index),device=labels.device))
        values = paths[idx,k-1]
        torch.testing.assert_close(values[index],paths[:,k-1],rtol=1.e-5,atol=1.e-5)
        scores.extend(values.tolist())
        events.extend([y,c,counts[tuple(y)]] for y,c in zip(ids.tolist(),n.tolist(),strict=True))
        prob = n.double()/len(labels)
        entropy.append(float(-(prob*prob.log()).sum()/k))
    return dict(events=events,draws=len(labels),scores={str(step):scores}), entropy


@torch.no_grad()
def assess(subject,model,banks,step):
    subject.eval()
    model.eval()
    rates = dict(snapshots=True)
    metrics = {}
    dev_ce = []
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for rows in banks["dev"][:32].split(4):
            logits,_ = subject(rows[:,:-1])
            dev_ce.append(F.cross_entropy(logits.flatten(0,1),rows[:,1:].reshape(-1)))
            del logits
        metrics["subject_dev_nats"] = float(torch.stack(dev_ce).mean())
        reference = rollout(subject,banks["train"][:512,:N])
        for split in ("dev","test"):
            samples = banks[split][:256,:N]
            labels = rollout(subject,samples)
            if not len(labels):
                raise ValueError("Empty autonomous panel")
            paths = model.score(labels,N,batch=8)
            if not paths.isfinite().all():
                raise ArithmeticError("Nonfinite autonomous scores")
            rates[split],entropy = panel(reference,labels,paths,step)
            metrics[split+"_excluded"] = len(samples)-len(labels)
            metrics[split+"_empirical_nats"] = entropy
            metrics[split+"_first_nats"] = float(-paths[:,0].mean())
            metrics[split+"_output_nats"] = float(-paths[:,-1].mean()/DEPTH)
    return metrics,rates
