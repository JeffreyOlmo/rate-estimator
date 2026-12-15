"""Run bounded jobs on the existing project volume. Writes only into new study paths."""

import json
import re
from pathlib import Path
import os

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = Path("/results/prefix-prism/interpreter-study-dec15-v1")
VOLUME = modal.Volume.from_name(os.environ.get("RATE_VOLUME", "rate-estimator-runs"), create_if_missing=False)
app = modal.App("arc-bidirectional-study-dec15", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0",
        "numpy==2.2.6",
        "scipy==1.16.1",
        "matplotlib==3.10.5",
        "transformers==4.46.3",
        "datasets==2.21.0",
        "huggingface-hub==0.36.0",
        "jaxtyping",
        "fancy-einsum",
        "blobfile",
        "boostedblob",
    )
    .env(
        {
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_XET": "1",
            "BLOBFILE_FORCE_GOOGLE_ANONYMOUS_AUTH": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "2",
        }
    )
    .add_local_dir(
        ROOT / "third_party/arc_lpe/lpe", "/root/lpe", ignore=["**/__pycache__/**"]
    )
    .add_local_dir(
        HERE,
        "/root/experiments/interpreter_study",
        ignore=["**/__pycache__/**", "*.md", "**/.pytest_cache/**"],
    )
)
for file in (
    "experiments/__init__.py",
    "experiments/posteriorbench_gap/__init__.py",
    "experiments/posteriorbench_gap/model.py",
    "experiments/posteriorbench_gap/material.py",
    "experiments/posteriorbench_gap/input_digests.json",
    "sequence_rates/__init__.py",
    "sequence_rates/marker/holdout.py",
    "sequence_rates/serial_model.py",
    "sequence_rates/marker/subject.py",
    "arc_lm/experiment.py",
    "arc_lm/route_paths.py",
    "research/prism_arc_assets.py",
):
    image = image.add_local_file(ROOT / file, "/root/" + file)
for file, local in [
    ("corpus.json", "prism-arc-eight-law-sequence-corpus-100x/manifest.json"),
    ("marker.json", "gelu1-neuron-conjunction-two-groups/verification.json"),
]:
    image = image.add_local_file(
        ROOT / "artifacts/prefix-prism" / local, "/study/" + file
    )


@app.function(
    image=image,
    serialized=True,
    volumes={"/results": VOLUME},
    cpu=4,
    memory=32768,
    gpu="A10G",
    timeout=14400,
    max_containers=1,
    retries=0,
)
def worker(stage, config):
    import torch
    import time
    from pathlib import Path
    from experiments.interpreter_study import common

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.monotonic()
    VOLUME.reload()
    print(
        "Device",
        torch.cuda.get_device_name(),
        torch.__version__,
        stage,
        config,
        flush=True,
    )
    target = Path(STUDY) / config["name"]
    target.mkdir(exist_ok=False, parents=True)
    common.save_manifest(target, stage, config)
    VOLUME.commit()
    if stage in ("prepare", "reference", "panel", "other", "expand"):
        from experiments.interpreter_study import real_data as task
    elif stage in ("gelu", "score", "recheck"):
        from experiments.interpreter_study import gelu as task
    elif stage in ("meta", "meta_eval", "teachers", "more"):
        from experiments.interpreter_study import meta as task
    elif stage in ("finite", "finite_eval"):
        from experiments.interpreter_study import finite as task
    elif stage == "edits":
        from experiments.interpreter_study import edits as task
    elif stage == "conditional":
        from experiments.interpreter_study import conditional as task
    elif stage == "widths":
        from experiments.interpreter_study import widths as task
    elif stage == "dependence":
        from experiments.interpreter_study import dependence as task
    elif stage == "timing":
        from experiments.interpreter_study import timing as task
    else:
        raise ValueError(stage)
    result = task.run(stage, target, config, VOLUME.commit)
    common.save_json(
        target / "complete.json", dict(stage=stage, elapsed=time.monotonic() - t0)
    )
    VOLUME.commit()
    # Return study-local array summaries only, never the training bank or weights.
    files = {p.name: p.read_bytes() for p in target.glob("metrics-*.npz")}
    return str(target), result, files


@app.local_entrypoint()
def main(stage: str, name: str, config: str = "{}"):
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,86}", name):
        raise ValueError("Need a fresh experiment name")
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
    path, summary, files = call.get()
    for key, content in files.items():
        if Path(key).name != key or not key.endswith(".npz"):
            raise ValueError(key)
        (dest / key).write_bytes(content)
    (dest / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )
    print("Completed", path, flush=True)
