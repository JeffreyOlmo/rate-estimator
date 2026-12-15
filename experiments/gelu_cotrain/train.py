"""One shuffled pass over the screened Pile corpus. Restore both learners together."""
from dataclasses import asdict
from pathlib import Path
import math
import json
import time

import torch

from .data import load
from .subject import Subject,Shape
from .model import Mirror
from .evaluate import assess,N,DEPTH
from .optimize import step

SEED = 7561
BATCH = 8


def write(path,obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix==".pt":
        torch.save(obj,tmp)
    elif path.suffix==".jsonl":
        tmp.write_text("".join(json.dumps(x,allow_nan=False)+"\n" for x in obj))
    else:
        tmp.write_text(json.dumps(obj,allow_nan=False,separators=(",",":")))
    tmp.replace(path)


def run(root,commit):
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    data,stats=load()
    rows=len(data["train"])
    steps=math.ceil(rows/BATCH)
    cfg=Shape()
    subject=Subject(cfg).cuda()
    torch.manual_seed(SEED+1)
    model=Mirror(cfg).cuda()
    lm_opt=torch.optim.AdamW(subject.parameters(),lr=.0005,betas=(.9,.95),weight_decay=.1,fused=True)
    est_opt=torch.optim.AdamW(model.parameters(),lr=.0003,betas=(.9,.95),weight_decay=.01,fused=True)
    if {id(x) for x in subject.parameters()} & {id(x) for x in model.parameters()}:
        raise RuntimeError("Shared parameters")
    settings=dict(task="gelu_cotrain",mode="permutation",steps=steps,width=cfg.width,heads=cfg.heads,
                  depth=1,batch=BATCH,seed=SEED,native=True,mirror_native=True,normalize_exchange=True,
                  parameters=sum(p.numel() for p in model.parameters()),
                  subject_parameters=sum(p.numel() for p in subject.parameters()),subject=asdict(cfg),
                  warmup=256,interval=512,subject_lr=.0005,lr=.0003,estimator_inputs=cfg.context-1,
                  labels="teacher-forced greedy",evaluation="autonomous greedy",epoch_windows=rows)
    meta=dict(prompt_id="Pile",n=N,m=DEPTH,raw=sum(s["windows"]+s["excluded"] for s in stats.values()),
              native_retained=sum(map(len,data.values())),counts={k:len(v) for k,v in data.items()})
    order=torch.randperm(rows,generator=torch.Generator().manual_seed(SEED+2))
    draw=torch.Generator().manual_seed(SEED+3)
    masks=torch.Generator().manual_seed(SEED+4)
    history=[]
    prev=0
    slot="b"
    cursor=root/"cursor.json"
    if cursor.exists():
        state=json.loads(cursor.read_text())
        slot=state["slot"]
        ck=torch.load(root/(slot+".pt"),map_location="cpu",weights_only=True)
        if (ck["stats"]!=stats or ck["settings"]!=settings or ck["step"]!=state["step"]
                or not torch.equal(order,ck["order"])):
            raise ValueError("Checkpoint does not match the current experiment")
        subject.load_state_dict(ck["subject"])
        model.load_state_dict(ck["estimator"])
        lm_opt.load_state_dict(ck["lm_optimizer"])
        est_opt.load_state_dict(ck["est_optimizer"])
        draw.set_state(ck["draw"])
        masks.set_state(ck["masks"])
        prev=ck["step"]
        history=ck["history"]
        del ck
    write(root/"settings.json",dict(meta=meta,settings=settings))
    write(root/"split_audit.json",stats)
    commit()
    print("Ready",meta,settings,"starting from",prev,torch.cuda.get_device_name(),flush=True)
    banks={k:x.cuda().long() for k,x in data.items()}
    del data
    start=time.monotonic()-(history[-1]["seconds"] if history else 0.)
    sums=[]
    for i in range(prev+1,steps+1):
        subject.train()
        model.train()
        idx=order[(i-1)*BATCH:i*BATCH]
        x=banks["train"][idx]
        peers=banks["discovery"][torch.randint(len(banks["discovery"]),(len(x),2),generator=draw),:-1]
        factor=min(i/settings["warmup"],1.)
        lm_opt.param_groups[0]["lr"]=settings["subject_lr"]*factor
        est_opt.param_groups[0]["lr"]=settings["lr"]*factor
        stat=step(subject,model,lm_opt,est_opt,x,peers,masks)
        sums.append(stat)
        if i in (1,16) or i%128==0:
            print("Training",i,"LM / estimator CE",stat[:2].tolist(),flush=True)
        if i not in (1,128,steps) and i%settings["interval"]:
            continue
        vals=torch.stack(sums)
        totals=vals.sum(0).tolist()
        mean=vals.mean(0).tolist()
        sums.clear()
        metrics,rates=assess(subject,model,banks,i)
        row=dict(step=i,subject_train_nats=mean[0],train_nats=mean[1],
                 teacher_nats=totals[4]/totals[5],input_nats=totals[6]/totals[7],
                 excluded_teacher_windows=int(totals[8]),tokens=min(i*BATCH,rows)*(cfg.context-1),
                 grad_subject_max=float(vals[:,2].max()),grad_estimator_max=float(vals[:,3].max()),
                 seconds=round(time.monotonic()-start,2),**metrics)
        history.append(row)
        # Events change as the subject trains. Keep the panel and denominator
        # paired at each point, and expose only the current panel to the UI.
        write(root/f"rates-{i:06}.json",rates)
        write(root/"dashboard_rates.json",rates)
        write(root/"history.jsonl",history)
        commit()
        print("Validation",row,flush=True)
        if i==1:
            continue
        slot="a" if slot=="b" else "b"
        snap=dict(step=i,settings=settings,stats=stats,order=order,history=history,
                  draw=draw.get_state(),masks=masks.get_state(),
                  subject=subject.state_dict(),estimator=model.state_dict(),
                  lm_optimizer=lm_opt.state_dict(),est_optimizer=est_opt.state_dict())
        write(root/(slot+".pt"),snap)
        commit()
        write(cursor,dict(step=i,slot=slot))
        commit()
        print("Saved both networks and optimizers",i,flush=True)
    return dict(steps=steps,final=history[-1])
