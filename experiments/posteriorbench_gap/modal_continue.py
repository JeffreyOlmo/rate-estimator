"""Start one detached Modal training chain and relay only its dashboard data."""
import argparse
import json
from pathlib import Path
import os
import time

import modal


ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("RATE_DATA", "data")).resolve()
OUT = ROOT / "artifacts/posteriorbench-gap-wc0055-v1"
BASE = "prefix-prism/posteriorbench-gap/"
PARENT = "qwen-15-w64-64masks"
NAMES = {64:"qwen-15-w64-continuous", 256:"qwen-w256-continuous"}
VOLUME = modal.Volume.from_name(os.environ.get("RATE_VOLUME", "rate-estimator-runs"), create_if_missing=False)


def make_image(width, data=DATA):
    image = (modal.Image.debian_slim(python_version="3.11")
             .pip_install("torch==2.8.0", "numpy==2.2.6")
             .pip_install("transformers==5.13.1","safetensors==0.8.0"))
    files = ["experiments/__init__.py", "experiments/qwen_operator/__init__.py",
             "experiments/qwen_operator/panel.py", "experiments/posteriorbench_gap/material.py", "experiments/posteriorbench_gap/input_digests.json"]
    for name in ("__init__", "model", "train", "prepare", "sampled", "sampled_eval",
                 "fixed_masks", "multiprompt", "training_speed", "modal_replay", "continuous"):
        files.append(f"experiments/posteriorbench_gap/{name}.py")
    for name in files:
        image = image.add_local_file(ROOT / name, "/root/" + name)
    prefix = "/data/" if width == 64 else "/"
    for name in ("config.json", "model.safetensors.index.json", "model.safetensors-00001-of-00001.safetensors"):
        image = image.add_local_file(data/"qwen"/name, prefix+"qwen/"+name)
    if width == 256:
        folder = OUT / "sampled50-permutation-8192"
        image = image.add_local_file(folder / "bank.pt", "/previous/bank.pt")
        for name in ("last.pt","best.pt","history.jsonl","dashboard_rates.json","settings.json"):
            image = image.add_local_file(folder/"permutation-w256-8192"/name, "/previous/"+name)
    else:
        prompts = json.loads((Path(__file__).with_name("reference_schedule.json")).read_text())["settings"]["prompts"]
        for pid in prompts:
            name = "posteriorbench-native-4096-v1/"+pid+".pt"
            image = image.add_local_file(data/name, "/data/"+name)
    return image


def train(worker, width, root, prior, target, stride, volume):
    from experiments.posteriorbench_gap.continuous import run_block
    volume.reload()
    if run_block(width, root, prior, target, volume.commit):
        call = worker.spawn(worker, width, root, prior, target + stride, stride, volume)
        print("Next block", call.object_id, flush=True)
        return call.object_id
    raise RuntimeError("Stale training block")


def handoff(worker, root, prior, volume):
    # Wait for the original 64-mask pass to publish its final checkpoint.
    while True:
        volume.reload()
        folder = Path(prior)
        logs = folder / "history.jsonl"
        if logs.exists():
            steps = json.loads((folder/"settings.json").read_text())["settings"]["steps"]
            last = json.loads(logs.read_text().splitlines()[-1])["step"]
            if last == steps:
                return worker.spawn(worker, 64, root, prior, 2*steps, steps, volume).object_id
        time.sleep(45)


def relay(name, call):
    path = BASE + name + "/"
    local = OUT / name
    local.mkdir(exist_ok=True)
    previous = 0

    def read(file):
        return b"".join(VOLUME.read_file(path + file))

    while True:
        try:
            next_id = call.get(timeout=20)
        except TimeoutError:
            next_id = None
        if next_id:
            print("Following", next_id, flush=True)
            call = modal.FunctionCall.from_id(next_id)
        try:
            state = json.loads(read("cursor.json"))
            if state["step"] <= previous:
                continue
            for file in ("settings.json", "history.jsonl", "dashboard_rates.json"):
                tmp = local / (file + ".new")
                tmp.write_bytes(read(state["slot"]+"/"+file))
                tmp.replace(local / file)
            previous = state["step"]
            print("Published", state, flush=True)
        except FileNotFoundError:
            pass
        except Exception as exc:
            print("Dashboard transfer will retry", type(exc).__name__, str(exc)[:180], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, choices=[64,256], required=True)
    p.add_argument("--recover", action="store_true", help="Use only after the previous app has stopped")
    args = p.parse_args()
    width = args.width
    name = NAMES[width]
    root = "/results/"+BASE+name
    prior = "/results/"+BASE+PARENT if width == 64 else "/previous"
    if (OUT / name).exists() and not args.recover:
        raise FileExistsError("This chain already has a local relay directory")
    app = modal.App("posteriorbench-"+name, include_source=False)
    worker = app.function(image=make_image(width), serialized=True, volumes={"/results":VOLUME},
                          timeout=86400, cpu=6, memory=73728 if width==64 else 24576,
                          gpu="A10G", max_containers=1, retries=2)(train)
    if width == 64:
        gate = app.function(serialized=True, cpu=0.125, memory=512, timeout=86400,
                            volumes={"/results":VOLUME}, retries=2)(handoff)
    with modal.enable_output(), app.run(detach=True):
        try:
            state = json.loads(b"".join(VOLUME.read_file(BASE + name + "/cursor.json")))
        except FileNotFoundError:
            state = {}
        if state and not args.recover:
            raise FileExistsError("Existing training chain")
        if width == 64 and not state:
            call = gate.spawn(worker, root, prior, VOLUME)
        else:
            stride = 8192 if width == 256 else json.loads((Path(__file__).with_name("reference_schedule.json")).read_text())["settings"]["steps"]
            target = (state.get("step",0)//stride + 1)*stride
            call = worker.spawn(worker, width, root, prior, target, stride, VOLUME)
        print("Started", name, call.object_id, flush=True)
        relay(name, call)


if __name__ == "__main__":
    main()
