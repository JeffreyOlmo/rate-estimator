"""Launch the shared 15-prompt Qwen run on Modal and relay dashboard snapshots."""

import argparse
import json
from pathlib import Path
import os

import modal


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get("RATE_DATA", "data")).resolve()
NATIVE = "posteriorbench-native-4096-v1"
SETTINGS = json.loads((ROOT / "artifacts/qwen-operator/main/source.json").read_text())["source_settings"]
PROMPTS = SETTINGS["train_prompts"]
if len(set(PROMPTS)) != 15 or len(PROMPTS) != 15 or set(PROMPTS).intersection(SETTINGS["heldout_prompts"]):
    raise ValueError("Expected the archived 15 training prompts and separate holdouts")

app = modal.App("posteriorbench-qwen-15", include_source=False)
volume = modal.Volume.from_name(os.environ.get("RATE_VOLUME", "rate-estimator-runs"), create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", "numpy==2.2.6")
         .pip_install("transformers==5.13.1","safetensors==0.8.0"))

files = ["experiments/__init__.py", "experiments/qwen_operator/__init__.py",
         "experiments/qwen_operator/panel.py", "experiments/posteriorbench_gap/material.py", "experiments/posteriorbench_gap/input_digests.json"]
for name in ("__init__", "model", "prepare", "sampled", "sampled_eval", "fixed_masks", "training_speed", "multiprompt"):
    files.append(f"experiments/posteriorbench_gap/{name}.py")
for name in files:
    image = image.add_local_file(ROOT / name, "/root/" + name)
for name in ("config.json", "model.safetensors.index.json", "model.safetensors-00001-of-00001.safetensors"):
    image = image.add_local_file(SOURCE/"qwen"/name, "/data/qwen/"+name)
for pid in PROMPTS:
    name = NATIVE+"/"+pid+".pt"
    image = image.add_local_file(SOURCE/name, "/data/"+name)


@app.function(image=image, serialized=True, is_generator=True, volumes={"/results":volume},
              timeout=43200, cpu=6, memory=73728, gpu="A10G", max_containers=1)
def fit(prompts, steps, location, masks_per_record, engine="dense"):
    from experiments.posteriorbench_gap.multiprompt import run
    yield from run(prompts, steps, location, volume.commit, masks_per_record, engine)


def save(dest, name, value):
    tmp = dest / (name+".tmp")
    tmp.write_text(value if isinstance(value, str) else json.dumps(value, allow_nan=False, separators=(",",":")))
    tmp.replace(dest/name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name")
    p.add_argument("--engine", choices=("dense","packed","graph","graph-bf16"), default="dense",
                   help="Original dense replay, packed replay, FP32 CUDA graphs, or mixed-precision CUDA graphs")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, help="Legacy random draws with replacement")
    budget.add_argument("--masks-per-record", type=int, choices=(64,))
    args = p.parse_args()
    if args.steps is None:
        args.masks_per_record = 64
    elif args.steps < 1:
        raise ValueError("Need a positive number of steps")
    if args.name is None:
        args.name = "qwen-15-w64-64masks" if args.masks_per_record else f"qwen-15-w64-{args.steps}"
        if args.engine != "dense":
            args.name += "-" + args.engine
    if not args.name.startswith("qwen-15-") or Path(args.name).name!=args.name:
        raise ValueError("Choose a fresh run name")
    dest = ROOT/"artifacts/posteriorbench-gap-wc0055-v1"/args.name
    if dest.exists():
        raise FileExistsError(dest)
    remote = "/results/prefix-prism/posteriorbench-gap/"+args.name
    finished = False
    with modal.enable_output(), app.run(detach=True):
        print("Modal checkpoints", remote, flush=True)
        for kind, *values in fit.remote_gen(PROMPTS, args.steps, remote, args.masks_per_record, args.engine):
            if kind == "setup":
                dest.mkdir(parents=True, exist_ok=False)
                save(dest,"settings.json",values[0])
                print("Cohort",values[0],flush=True)
            elif kind == "prepared":
                print("Ready", values[0]["prompt"], flush=True)
            elif kind in ("checkpoint", "delta"):
                if kind == "checkpoint":
                    logs, rates = values
                else:
                    log, best, scores = values
                    if log["step"] <= logs[-1]["step"]:
                        raise RuntimeError("Out-of-order snapshot")
                    logs.append(log)
                    rates["best"] = best
                    for split, panel in scores.items():
                        cut = len(rates[split]["events"])
                        extra = rates[split].get("extended")
                        if len(panel) != cut + (len(extra["events"]) if extra else 0):
                            raise RuntimeError("Event count changed")
                        rates[split]["scores"][str(log["step"])] = panel[:cut]
                        if extra:
                            extra["scores"][str(log["step"])] = panel[cut:]
                save(dest,"history.jsonl","".join(json.dumps(x)+"\n" for x in logs))
                save(dest,"dashboard_rates.json",rates)
                print("Published",logs[-1]["step"],logs[-1]["dev_output_nats"],flush=True)
            elif kind == "complete":
                save(dest,"metrics.json",values[0])
                print("Joint NLL",values[0]["joint_response_nats_per_token"],flush=True)
                finished = True
    if not finished:
        raise ValueError("Incomplete remote result stream")


if __name__ == "__main__":
    main()
