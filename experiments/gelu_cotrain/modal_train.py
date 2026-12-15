"""Detached GPU cotraining with a metrics-only dashboard relay."""
import argparse
import json
from pathlib import Path
import os
import time

import modal

ROOT=Path(__file__).resolve().parents[2]
NAME="gelu-1l-pile-cotrain"
REMOTE="prefix-prism/posteriorbench-gap/"+NAME+"/"
LOCAL=ROOT/"artifacts/posteriorbench-gap-wc0055-v1"/NAME
VOLUME=modal.Volume.from_name(os.environ.get("RATE_VOLUME", "rate-estimator-runs"),create_if_missing=False)


def work(volume,folder):
    from experiments.gelu_cotrain.train import run
    volume.reload()
    return run(folder,volume.commit)


def cache_rate_panels(history,read):
    """Publish a dashboard-only history. The subject's event table changes each step."""
    view=LOCAL.parent/".calibration"/NAME
    path=view/"dashboard_rates.json"
    panels=json.loads(path.read_bytes())["byStep"] if path.exists() else {}
    steps=[str(json.loads(line)["step"]) for line in history.splitlines()]
    if list(panels)==steps:
        return
    latest=json.loads((LOCAL/"dashboard_rates.json").read_bytes())
    for step in steps:
        if step in panels:
            continue
        panel=latest if step in latest["test"]["scores"] else json.loads(read(f"rates-{int(step):06}.json"))
        for split in ("dev","test"):
            table=panel[split]
            if len(table["scores"][step])!=len(table["events"]) or table["draws"]<=0:
                raise ValueError(f"Invalid {split} calibration panel at step {step}")
        panels[step]=panel
    config=json.loads((LOCAL/"settings.json").read_bytes())
    config["settings"]["calibration_for"]=NAME
    view.mkdir(exist_ok=True,parents=True)
    for dest,obj in [(path,{"byStep":{step:panels[step] for step in steps}}),(view/"settings.json",config)]:
        tmp=dest.with_suffix(".new")
        tmp.write_text(json.dumps(obj,allow_nan=False,separators=(",",":")))
        tmp.replace(dest)


def display():
    def read(name):
        return b"".join(VOLUME.read_file(REMOTE+name))
    history=read("history.jsonl")
    last=json.loads(history.splitlines()[-1])["step"]
    path=LOCAL/"history.jsonl"
    if path.exists() and json.loads(path.read_bytes().splitlines()[-1])["step"]==last:
        cache_rate_panels(history,read)
        return last
    files={"settings.json":read("settings.json"),"dashboard_rates.json":read(f"rates-{last:06}.json"),
           "history.jsonl":history}
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name,raw in files.items():
        tmp=LOCAL/(name+".new")
        tmp.write_bytes(raw)
        tmp.replace(LOCAL/name)
    cache_rate_panels(history,read)
    print("Published",last,flush=True)
    return last


def relay(call):
    while True:
        done=None
        if call:
            try:
                done=call.get(timeout=20)
            except TimeoutError:
                pass
        else:
            time.sleep(15)
        try:
            last=display()
            if done and last==done["steps"]:
                return
            if not call and last==json.loads((LOCAL/"settings.json").read_text())["settings"]["steps"]:
                return
        except FileNotFoundError:
            pass
        except Exception as err:
            print("Retrying dashboard",type(err).__name__,flush=True)
        if done:
            time.sleep(5)


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--display",action="store_true")
    args.add_argument("--resume",action="store_true",help="Only after the previous app has stopped")
    opts=args.parse_args()
    if opts.display:
        return relay(None)
    if LOCAL.exists() and not opts.resume:
        raise FileExistsError(LOCAL)
    app=modal.App(NAME,include_source=False)
    img=modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.8.0","numpy==2.2.6")
    for name in ["experiments/__init__.py","experiments/posteriorbench_gap/__init__.py",
                 "experiments/posteriorbench_gap/model.py"]+[
                 "experiments/gelu_cotrain/"+file+".py" for file in
                 ("__init__","data","subject","model","optimize","evaluate","train")]:
        img=img.add_local_file(ROOT/name,"/root/"+name)
    worker=app.function(image=img,serialized=True,volumes={"/results":VOLUME},
                        gpu="A10G",cpu=4,memory=12288,timeout=43200,max_containers=1,retries=2)(work)
    with modal.enable_output(),app.run(detach=True):
        try:
            b"".join(VOLUME.read_file(REMOTE+"settings.json"))
        except FileNotFoundError:
            if opts.resume:
                raise
        else:
            if not opts.resume:
                raise FileExistsError(REMOTE)
        call=worker.spawn(VOLUME,"/results/"+REMOTE)
        print("Submitted",call.object_id,flush=True)
        relay(call)


if __name__=="__main__":
    main()
