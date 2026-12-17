"""One GPU at a time, with separate reusable checkpoints for the three stages."""

from pathlib import Path
import json
import os
import re
import time

import modal


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/qwen"
VOLUME = modal.Volume.from_name(
    os.getenv("RATE_VOLUME", "rate-estimator-runs"), create_if_missing=False
)
app = modal.App("qwen-prefix-math", include_source=False)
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
)
for key in (
    "experiments/__init__.py",
    "experiments/rare_arc/__init__.py",
    "experiments/rare_arc/qwen/__init__.py",
    "experiments/rare_arc/qwen/native.py",
    "experiments/checkpoint_grid/__init__.py",
    "experiments/checkpoint_grid/self_update.py",
    "experiments/rare_arc/qwen/input_digests.json",
):
    image = image.add_local_file(ROOT / key, "/root/" + key)
for module in sorted((ROOT / "experiments/qwen_prefix_math").glob("*.py")):
    if not module.name.startswith("test_") and module.name not in (
        "launch.py",
        "smoke.py",
    ):
        image = image.add_local_file(
            module, "/root/experiments/qwen_prefix_math/" + module.name
        )
for name in (
    "config.json",
    "model.safetensors-00001-of-00001.safetensors",
    "tokenizer.json",
):
    image = image.add_local_file(SOURCE / name, "/data/qwen/" + name)
image = image.add_local_file(
    ROOT / "artifacts/qwen_prefix_math_data/problems.jsonl", "/data/math/problems.jsonl"
)


@app.function(
    image=image,
    serialized=True,
    gpu=["H100", "A100-80GB", "A100", "L40S"],
    cpu=3,
    memory=16384,
    volumes={"/results": VOLUME},
    timeout=7200,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def compute(stage, name, source):
    from experiments.rare_arc.qwen import native
    import torch
    import time
    from pathlib import Path

    VOLUME.reload()
    root = Path("/results/prefix-prism")
    out = root / name
    out.mkdir(parents=True, exist_ok=False)
    parent = root / source if source else None
    begin = time.monotonic()

    def progress(row):
        msg = dict(**row, elapsed_s=round(time.monotonic() - begin, 2))
        print(msg, flush=True)
        native.write(out / "progress.json", msg)
        if row.get("step", 0) % 4 == 0:
            VOLUME.commit()

    progress(
        dict(
            stage=stage, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)
        )
    )
    native.write(
        out / "device.json",
        dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)),
    )
    if stage == "bank":
        from experiments.qwen_prefix_math.bank import run

        result = run(out, progress)
    elif stage in ("estimate", "pipeline"):
        from experiments.qwen_prefix_math.estimate import run

        result = run(out, parent, progress)
        if stage == "pipeline":
            from experiments.qwen_prefix_math.benchmark import run as compare
            import gc

            progress(result)
            gc.collect()
            torch.cuda.empty_cache()
            result = compare(out, out, progress)
    elif stage == "benchmark":
        from experiments.qwen_prefix_math.benchmark import run

        result = run(out, parent, progress)
    else:
        raise ValueError(stage)
    progress(result)
    VOLUME.commit()
    return [p.name for p in out.glob("*.json") if p.stat().st_size < 20_000_000]


def mirror(folder, keys):
    for name in keys:
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError(name)
        content = b"".join(VOLUME.read_file(f"prefix-prism/{folder.name}/{name}"))
        json.loads(content)
        (folder / name).write_bytes(content)


def follow(folder):
    call = modal.FunctionCall.from_id((folder / "call.txt").read_text().strip())
    last = None
    while True:
        try:
            files = call.get(timeout=30)
            break
        except TimeoutError:
            try:
                mirror(folder, ["progress.json"])
                current = (folder / "progress.json").read_text()
                if current != last:
                    row = json.loads(current)
                    print(row, flush=True)
                    last = current
                    if row["stage"] in ("fit_done", "optimized", "optimize", "eval"):
                        if (
                            not (folder / "rates.json").exists()
                            and json.loads((folder / "request.json").read_text())[
                                "stage"
                            ]
                            == "pipeline"
                        ):
                            mirror(folder, ["rates.json"])
                        if (
                            row["stage"] == "eval"
                            and not (folder / "optimization.json").exists()
                        ):
                            mirror(folder, ["optimization.json"])
            except Exception:
                pass
    for attempt in range(6):
        try:
            mirror(folder, files)
            print("Saved", folder, files, flush=True)
            return
        except Exception:
            if attempt == 5:
                raise
            time.sleep(4)


@app.local_entrypoint()
def launch(stage: str, name: str, source: str = ""):
    if stage not in ("bank", "estimate", "benchmark", "pipeline") or any(
        not re.fullmatch("qwen_prefix_math_[a-z0-9_]+", key)
        for key in (name, source)
        if key
    ):
        raise ValueError("Invalid stage or run name")
    if not name or (stage != "bank" and not source):
        raise ValueError("Supply a fresh name and a parent for later stages")
    folder = ROOT / "artifacts" / name
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "request.json").write_text(
        json.dumps(dict(stage=stage, name=name, source=source))
    )
    if stage == "pipeline":
        # Wait locally. Never occupy a GPU while another job is generating data.
        bank = ROOT / "artifacts" / source
        request = json.loads((bank / "request.json").read_text())
        if request["stage"] != "bank" or request["name"] != source:
            raise ValueError("Expected a Qwen continuation bank")
        if not (bank / "bank.json").exists():
            print("Waiting for the on-policy bank", source, flush=True)
            call_id = (bank / "call.txt").read_text().strip()
            files = modal.FunctionCall.from_id(call_id).get()
            if "bank.json" not in files:
                raise ValueError("Bank did not complete")
            mirror(bank, ["bank.json"])
        report = json.loads((bank / "bank.json").read_text())
        if len(report["metrics"]) != report["config"]["updates"]:
            raise ValueError("Incomplete bank")
    call = compute.spawn(stage, name, source)
    (folder / "call.txt").write_text(call.object_id + "\n")
    print(name, call.object_id, flush=True)
    follow(folder)


if __name__ == "__main__":
    import sys

    follow(Path(sys.argv[1]))
