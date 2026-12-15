"""Paired ablation of estimator-only and importance-corrected interventions."""
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from experiments.posteriorbench_gap.model import random_subset,clip_unit_norm
from .subject import Subject
from .model import Mirror,teacher_examples
from .data import load
from .evaluate import N
from .train import BATCH,SEED,write
from .rate_events import ARMS,LEFT,RIGHT,LABELS,ENDS,filter_rows,masked_examples
from .rate_gradient import objective,COEFF,DRAWS,EPSILON,PERIOD,WARMUP
from .rate_eval import measure,contrasts


def new_lane():
    torch.manual_seed(SEED)
    s=Subject().cuda()
    torch.manual_seed(SEED+1)
    m=Mirror().cuda()
    a=torch.optim.AdamW(s.parameters(),lr=.0005,betas=(.9,.95),weight_decay=.1,fused=True)
    b=torch.optim.AdamW(m.parameters(),lr=.0003,betas=(.9,.95),weight_decay=.01,fused=True)
    return s,m,a,b


def update(lane,arm,step,tokens,peers,random_mask,pool,draws):
    s,m,a,b=lane
    s.train()
    m.train()
    a.zero_grad(set_to_none=True)
    b.zero_grad(set_to_none=True)
    factor=min(step/256.,1.)
    a.param_groups[0]["lr"]=.0005*factor
    b.param_groups[0]["lr"]=.0003*factor
    extra=None
    if arm!="clean" and step>WARMUP and (step-WARMUP-1)%PERIOD==0:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            aux,diag=objective(arm,s,m,pool,draws)
        (COEFF*aux).backward()
        if any(p.grad is not None for p in m.parameters()):
            raise RuntimeError("Rate loss reached estimator parameters")
        if arm=="probe" and s.readout.weight.grad is not None:
            raise RuntimeError("Probe accessed subject output weights")
        norm=torch.stack([p.grad.norm() for p in s.parameters() if p.grad is not None]).norm()
        if not torch.isfinite(norm) or norm==0:
            raise ArithmeticError("Invalid rate gradient")
        extra=torch.cat((diag,norm.detach()[None]))
        del aux
    x=tokens[:,:-1]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits,tape=s(x)
        y=logits.detach().argmax(-1)
        lm=F.cross_entropy(logits.flatten(0,1),tokens[:,1:].reshape(-1))
    lm.backward()
    del logits
    _,tape,keep=teacher_examples(x,y,tape)
    if not len(tape):
        raise ValueError("Missing eligible native trajectories")
    ids,hidden,target,banned=masked_examples(x[keep],y[keep],random_mask[keep])
    with torch.autocast("cuda",dtype=torch.bfloat16):
        features=m(ids,hidden,tape,peers[keep])
    target=target.repeat(3,1)
    r,c=target.nonzero(as_tuple=True)
    losses=-m.head.logp(features[r,c].float(),ids[r%len(ids),c])
    ce=(losses/target.sum(1)[r]).sum()/len(features)
    ce.backward()
    clip_unit_norm(s)
    clip_unit_norm(m)
    if not torch.isfinite(ce.detach()+lm.detach()):
        raise ArithmeticError("Nonfinite training loss")
    a.step()
    b.step()
    return torch.stack((lm.detach(),ce.detach(),banned.sum(),(~keep).sum())),extra


@torch.no_grad()
def evaluate(lanes,prompts,dev,logs,step):
    report={}
    for name,(s,m,a,b) in lanes.items():
        s.eval()
        m.eval()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lm=torch.stack([F.cross_entropy(s(x[:,:-1])[0].flatten(0,1),x[:,1:].reshape(-1))
                            for x in dev[:32].split(4)]).mean()
        row=measure(s,prompts)
        vals,extras=logs[name]
        row.update(subject_dev_nats=float(lm))
        if vals:
            v=torch.stack(vals)
            row.update(lm_train=float(v[:,0].mean()),estimator_train=float(v[:,1].mean()),
                       labels_censored=int(v[:,2].sum()),trigger_windows=int(v[:,3].sum()))
        if extras:
            stat=torch.stack(extras).mean(0).tolist()
            row.update(auxiliary_nll=stat[0],ess=stat[1],proposal_tv=stat[2],rate_grad_norm=stat[3])
        row.update(contrasts(row,report.get("clean",row)))
        report[name]=row
        print("Panel",step,name,"geometric target lift",row["target_geomean"],
              "specificity",row["specific_fold"],"labels censored",row.get("labels_censored"),flush=True)
    if "posterior" in report:
        report["posterior"]["vs_uniform"]=contrasts(report["posterior"],report["uniform"])
    return report


def run(root,commit):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    data,stats=load()
    data,audit=filter_rows(data)
    total=len(data["train"])
    steps=math.ceil(total/BATCH)
    info=dict(names=list(ARMS),targets=[a+b for a,b in zip(LABELS,ENDS)],left=list(LEFT),
              right=list(RIGHT),alias=387,stats=stats,holdout=audit,steps=steps,
              seed=SEED,draws=DRAWS,coefficient=COEFF,period=PERIOD,warmup=WARMUP,mixture=EPSILON,
              context=N,train_rows=total,dev_draws=1024)
    print("Clean split",audit,"target",steps,"device",torch.cuda.get_device_name(),flush=True)
    order=torch.randperm(total,generator=torch.Generator().manual_seed(SEED+2))
    gen=[torch.Generator().manual_seed(SEED+i) for i in (3,4,5)]
    draw,mg,rg=gen
    prev,slot,history=0,"b",[]
    cursor=root/"cursor.json"
    lanes={"clean":new_lane()}
    if cursor.exists():
        point=json.loads(cursor.read_text())
        slot=point["slot"]
        saved=torch.load(root/(slot+".pt"),weights_only=True,map_location="cpu")
        prev=saved["step"]
        if (info!=saved["settings"] or prev!=point["step"] or not torch.equal(order,saved["order"])):
            raise ValueError("Checkpoint or Pile subset mismatch")
        for key,values in saved["lanes"].items():
            if key not in lanes:
                lanes[key]=new_lane()
            for obj,weights in zip(lanes[key],values,strict=True):
                obj.load_state_dict(weights)
        history=saved["history"]
        for g,state in zip(gen,saved["rng"],strict=True):
            g.set_state(state)
        del saved
    write(root/"settings.json",info)
    write(root/"history.jsonl",history)
    commit()
    banks={k:v.cuda().long() for k,v in data.items()}
    del data
    logs={k:([],[]) for k in ARMS}
    start=time.monotonic()-(history[-1]["seconds"] if history else 0)
    for i in range(prev+1,steps+1):
        if i==WARMUP+1:
            for key in ARMS[1:]:
                lanes[key]=copy.deepcopy(lanes["clean"])
                s,m,a,b=lanes[key]
                if (next(s.parameters()) is not a.param_groups[0]["params"][0] or
                        next(m.parameters()) is not b.param_groups[0]["params"][0]):
                    raise ValueError("Optimizer lost its model")
            for j in (0,1):
                if len({next(t[j].parameters()).data_ptr() for t in lanes.values()})!=len(ARMS):
                    raise ValueError("Shared lane parameters")
            print("Branched from identical optimizer and model states",flush=True)
        idx=order[(i-1)*BATCH:i*BATCH]
        tokens=banks["train"][idx]
        peers=banks["discovery"][torch.randint(len(banks["discovery"]),(len(tokens),2),generator=draw),:-1]
        hidden=random_subset(len(tokens),2*(tokens.size(1)-1),mg).cuda()
        draws=torch.rand((3,DRAWS),generator=rg,dtype=torch.double).cuda()
        for name,lane in lanes.items():
            values,extra=update(lane,name,i,tokens,peers,hidden,banks["discovery"][:,:N],draws)
            logs[name][0].append(values)
            if extra is not None:
                logs[name][1].append(extra)
        if i in (1,16,129) or i%128==0:
            print("Update",i,"peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        if i not in (WARMUP,160,192,256,384,steps) and i%512:
            continue
        result=evaluate(lanes,banks["dev"][:1024,:N],banks["dev"],logs,i)
        row=dict(step=i,dev=result,seconds=round(time.monotonic()-start,2))
        if i==steps:
            row["test"]=evaluate(lanes,banks["test"][:,:N],banks["test"],logs,i)
        history.append(row)
        logs={k:([],[]) for k in ARMS}
        write(root/"history.jsonl",history)
        commit()
        if i not in (WARMUP,steps) and i%1024:
            continue
        slot="a" if slot=="b" else "b"
        snap=dict(settings=info,step=i,order=order,rng=[g.get_state() for g in gen],
                  lanes={k:[obj.state_dict() for obj in v] for k,v in lanes.items()},history=history)
        write(root/(slot+".pt"),snap)
        commit()
        write(cursor,dict(slot=slot,step=i))
        commit()
        print("Saved matched checkpoint",i,flush=True)
    return steps
