"""Single-GPU matched rate intervention. Local process copies only metrics."""
import argparse
import json
import time
from pathlib import Path
import os
import modal

ROOT=Path(__file__).resolve().parents[2]
NAME="gelu-pile-rare-pairs"
LOCAL=ROOT/"artifacts"/NAME
BASE="prefix-prism/"+NAME+"/"
VOLUME=modal.Volume.from_name(os.environ.get("RATE_VOLUME", "rate-estimator-runs"),create_if_missing=False)


def worker(volume,folder):
    from experiments.gelu_cotrain.rate_train import run
    volume.reload()
    return run(folder,volume.commit)


def display():
    def read(name):
        return b"".join(VOLUME.read_file(BASE+name))
    raw=read("history.jsonl")
    step=json.loads(raw.splitlines()[-1])["step"] if raw.strip() else 0
    dest=LOCAL/"history.jsonl"
    if dest.is_file() and dest.read_bytes()==raw:
        return step
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name,blob in (("settings.json",read("settings.json")),("history.jsonl",raw)):
        tmp=LOCAL/(name+".tmp")
        tmp.write_bytes(blob)
        tmp.replace(LOCAL/name)
    print("Mirrored metrics",step,flush=True)
    return step


def follow(call):
    while True:
        done=None
        if call:
            try:
                done=call.get(timeout=15)
            except TimeoutError:
                pass
        else:
            time.sleep(15)
        try:
            step=display()
            if done and step==done:
                return
            if not call and step==json.loads((LOCAL/"settings.json").read_text())["steps"]:
                return
        except FileNotFoundError:
            pass
        except Exception as exc:
            print("Retrying display",str(exc)[:120],flush=True)
        if done:
            time.sleep(5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--display",action="store_true")
    args=parser.parse_args()
    if args.display:
        return follow(None)
    if LOCAL.exists() and not args.resume:
        raise FileExistsError(LOCAL)
    img=modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.8.0","numpy==2.2.6")
    for path in ["experiments/__init__.py","experiments/posteriorbench_gap/__init__.py",
                 "experiments/posteriorbench_gap/model.py"]+["experiments/gelu_cotrain/"+f+".py"
                 for f in ("__init__","data","model","subject","optimize","evaluate","train",
                           "rate_events","rate_eval","rate_gradient","rate_train")]:
        img=img.add_local_file(ROOT/path,"/root/"+path)
    app=modal.App(NAME,include_source=False)
    train=app.function(image=img,serialized=True,volumes={"/results":VOLUME},gpu="H100",cpu=4,
                       memory=24576,max_containers=1,timeout=86400,retries=2)(worker)
    with modal.enable_output(),app.run(detach=True):
        try:
            b"".join(VOLUME.read_file(BASE+"settings.json"))
        except FileNotFoundError:
            if args.resume:
                raise
        else:
            if not args.resume:
                raise FileExistsError(BASE)
        call=train.spawn(VOLUME,"/results/"+BASE)
        print("Started",call.object_id,flush=True)
        follow(call)


if __name__=="__main__":
    main()
