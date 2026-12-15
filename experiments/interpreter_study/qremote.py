"""Qwen-only image, pinned to the archived study assets."""

from pathlib import Path
import os
import json
import re
import modal

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get("RATE_DATA", "data")).resolve()
STUDY = Path("/results/prefix-prism/interpreter-study-dec15-v1")
VOLUME = modal.Volume.from_name(os.environ.get("RATE_VOLUME", "rate-estimator-runs"), create_if_missing=False)
app = modal.App("arc-interpreter-qwen-dec15", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "numpy==2.2.6")
    .pip_install("transformers==5.13.1", "safetensors==0.8.0")
    .env(
        {
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "OMP_NUM_THREADS": "4",
        }
    )
    .add_local_dir(
        Path(__file__).resolve().parent,
        "/root/experiments/interpreter_study",
        ignore=["**/__pycache__/**", "*.md", "**/.pytest_cache/**"],
    )
)
for filename in (
    "experiments/__init__.py",
    "experiments/posteriorbench_gap/__init__.py",
    "experiments/posteriorbench_gap/model.py",
    "experiments/posteriorbench_gap/material.py", "experiments/posteriorbench_gap/input_digests.json",
):
    image = image.add_local_file(ROOT / filename, "/root/" + filename)
for filename in (
    "config.json",
    "model.safetensors.index.json",
    "model.safetensors-00001-of-00001.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
):
    image = image.add_local_file(SOURCE / "qwen" / filename, "/data/qwen/" + filename)
for f in sorted((SOURCE / "posteriorbench-native-4096-v1").glob("wc_*.pt")):
    image = image.add_local_file(f, "/data/posted/" + f.name)


@app.function(
    image=image,
    serialized=True,
    volumes={"/results": VOLUME},
    gpu="A10G",
    cpu=6,
    memory=45056,
    timeout=14400,
    retries=0,
    max_containers=1,
)
def worker(stage, cfg):
    import time
    import torch
    from experiments.interpreter_study import common
    from experiments.interpreter_study import qdata

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    VOLUME.reload()
    target = STUDY / cfg["name"]
    target.mkdir(parents=True, exist_ok=False)
    print("starting", stage, cfg, flush=True)
    common.save_manifest(target, stage, cfg)
    VOLUME.commit()
    if stage in ("qcheck", "qprepare"):
        result = qdata.run(stage, target, cfg, VOLUME.commit)
    else:
        from experiments.interpreter_study import qfit

        result = qfit.run(stage, target, cfg, VOLUME.commit)
    common.save_json(
        target / "complete.json", dict(stage=stage, elapsed=time.monotonic() - start)
    )
    VOLUME.commit()
    return result, {p.name: p.read_bytes() for p in target.glob("metrics-*.npz")}


@app.local_entrypoint()
def main(stage: str, name: str, config: str = "{}"):
    assert re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,86}", name)
    args = json.loads(config)
    args["name"] = name
    dest = ROOT / "artifacts/interpreter_study" / name
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "request.json").write_text(
        json.dumps(dict(stage=stage, config=args), indent=2) + "\n"
    )
    call = worker.spawn(stage, args)
    print("Remote ID", call.object_id, flush=True)
    (dest / "id.txt").write_text(call.object_id + "\n")
    result, files = call.get()
    for key, content in files.items():
        assert Path(key).name == key and key.endswith(".npz")
        (dest / key).write_bytes(content)
    (dest / "summary.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print("Completed", name, flush=True)
