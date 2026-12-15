"""Run or extend permutation-mask fits on a Modal A10G, streaming to the dashboard."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import modal

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "artifacts/posteriorbench-gap-wc0055-v1/sampled50-permutation"
SOURCE = [
    "experiments/__init__.py",
    "experiments/qwen_operator/__init__.py",
    "experiments/qwen_operator/panel.py",
    "experiments/posteriorbench_gap/material.py",
] + [
    "experiments/posteriorbench_gap/" + name + ".py"
    for name in (
        "__init__",
        "model",
        "train",
        "prepare",
        "evaluate",
        "sampled",
        "sampled_eval",
    )
]
DATA = ("bank.pt", "index.pt", "residuals.f16")
PREVIOUS = ("last.pt", "best.pt", "history.jsonl", "dashboard_rates.json")
RESULTS = ("events.csv", "metrics.json", "paths.pt", "best.pt", "last.pt")
app = modal.App("posteriorbench-permutation-widths", include_source=False)
image = modal.Image.debian_slim(
    python_version=f"{sys.version_info.major}.{sys.version_info.minor}"
).pip_install("torch==2.8.0", "numpy==2.2.6")


def run_ablation(widths, lr, warmup, steps, resume_steps, replay_model, normalize_exchange=False):
    import hashlib
    import json
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    import tempfile
    import time

    # Separate processes share one GPU. Each has its own torch state and
    # identical CPU generators for drawing trajectories, peers and masks.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in (
            ("bank.pt",) if replay_model else ("bank.pt", "index.pt", "residuals.f16")
        ):
            shutil.copyfile(Path("/replay") / name, root / name)
        env = dict(os.environ, PYTHONPATH="/root", PYTHONDONTWRITEBYTECODE="1")
        if replay_model:
            # Run the pinned, frozen decoder in a separate process so that
            # training receives the whole GPU after the cache is built.
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.posteriorbench_gap.modal_replay",
                    str(root),
                    str(steps),
                ],
                cwd="/root",
                env=env,
                check=True,
            )
            for width in widths:
                yield "table", width, "replay.json", (root / "replay.json").read_bytes()

        def command(stage):
            return [
                sys.executable,
                "-u",
                "-m",
                "experiments.posteriorbench_gap." + stage,
                "--device",
                "cuda",
                "--bank",
                str(root / "bank.pt"),
            ]

        jobs, previous, failures = {}, {}, []
        try:
            for width in widths:
                out = root / str(width)
                cmd = command("train") + [
                    "--out",
                    str(out),
                    "--mode",
                    "permutation",
                    "--mirror-native",
                    "--width",
                    str(width),
                    "--batch",
                    "4",
                    "--seed",
                    "6157",
                    "--interval",
                    "128",
                    "--steps",
                    str(steps),
                    "--lr",
                    str(lr),
                    "--warmup",
                    str(warmup),
                ]
                if normalize_exchange:
                    cmd.append("--normalize-exchange")
                if resume_steps:
                    cmd += [
                        "--resume-from",
                        f"/previous/{width}/last.pt",
                        "--inherit-history",
                    ]
                jobs[width] = ("train", subprocess.Popen(cmd, env=env, cwd="/root"))
            while jobs:
                for width, (stage, proc) in list(jobs.items()):
                    out = root / str(width)
                    status = proc.poll()
                    if stage == "train" and (out / "dashboard_rates.json").exists():
                        payload = (out / "dashboard_rates.json").read_bytes()
                        if previous.get(width) != payload:
                            history = (out / "history.jsonl").read_bytes()
                            step = json.loads(history.splitlines()[-1])["step"]
                            if str(step) in json.loads(payload)["dev"]["scores"]:
                                yield (
                                    "progress",
                                    width,
                                    (out / "settings.json").read_bytes(),
                                    history,
                                    payload,
                                )
                                previous[width] = payload
                    if status is None:
                        continue
                    if status:
                        failures.append((width, stage, status))
                        yield "failed", width, stage, status
                        del jobs[width]
                        continue
                    if stage == "train":
                        cmd = command("evaluate") + ["--run", str(out)]
                        jobs[width] = (
                            "evaluate",
                            subprocess.Popen(cmd, env=env, cwd="/root"),
                        )
                        yield "evaluating", width
                        continue
                    del jobs[width]
                    for name in ("events.csv", "metrics.json", "paths.pt"):
                        yield "table", width, name, (out / name).read_bytes()
                if jobs:
                    time.sleep(1)
            # Send tabular results for both widths before the larger snapshots.
            for name in ("best.pt", "last.pt"):
                for width in widths:
                    path = root / str(width) / name
                    if not path.is_file():
                        continue
                    digest = hashlib.sha256()
                    with path.open("rb") as file:
                        # Modal moves these larger chunks through its blob store.
                        while chunk := file.read(32 * 1024 * 1024):
                            digest.update(chunk)
                            yield "chunk", width, name, chunk
                    yield "end", width, name, digest.hexdigest()
            yield "finished", 0, failures
        finally:
            for _, proc in jobs.values():
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()


def write_atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def panel_path(steps):
    return PANEL if steps == 2048 else PANEL.with_name(f"{PANEL.name}-{steps}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--widths", nargs="+", type=int, choices=(64, 256), default=[64, 256]
    )
    p.add_argument("--lr", type=float, default=0.00015)
    p.add_argument("--warmup", type=int, default=128)
    p.add_argument("--suffix", default="")
    p.add_argument(
        "--normalize-exchange", action="store_true",
        help="Normalize both cross-attention sources and use separate -norm folders",
    )
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--resume-steps", type=int, default=0)
    p.add_argument(
        "--replay-model",
        type=Path,
        help="Build the activation cache on Modal from this pinned Qwen directory",
    )
    args = p.parse_args()
    if len(set(args.widths)) != len(args.widths) or "/" in args.suffix:
        raise ValueError("Choose unique widths and a local suffix")
    if not 0 <= args.resume_steps < args.steps:
        raise ValueError("Need a longer horizon than the previous checkpoint")
    panel = panel_path(args.steps)
    layout = "-norm" if args.normalize_exchange else ""
    mounted = image
    if args.replay_model:
        mounted = mounted.pip_install("transformers==5.13.1", "safetensors==0.8.0")
        for name in (
            "config.json",
            "model.safetensors.index.json",
            "model.safetensors-00001-of-00001.safetensors",
        ):
            mounted = mounted.add_local_file(args.replay_model / name, "/qwen/" + name)
        relative = "experiments/posteriorbench_gap/modal_replay.py"
        mounted = mounted.add_local_file(ROOT / relative, "/root/" + relative)
    for relative in SOURCE:
        mounted = mounted.add_local_file(ROOT / relative, "/root/" + relative)
    for name in ("bank.pt",) if args.replay_model else DATA:
        mounted = mounted.add_local_file(panel / name, "/replay/" + name)
    if args.resume_steps:
        for width in args.widths:
            source = (
                panel_path(args.resume_steps)
                / f"permutation-w{width}-{args.resume_steps}{layout}"
            )
            for name in PREVIOUS:
                path = source / name
                if not path.is_file():
                    raise FileNotFoundError(path)
                mounted = mounted.add_local_file(path, f"/previous/{width}/{name}")
    folders = {
        w: panel / f"permutation-w{w}-{args.steps}{layout}{args.suffix}" for w in args.widths
    }
    for folder in folders.values():
        if folder.exists():
            raise FileExistsError(folder)
    complete = False
    remote = app.function(
        image=mounted,
        gpu="A10G",
        cpu=4,
        memory=16384,
        timeout=3600,
        serialized=True,
        is_generator=True,
        max_containers=1,
    )(run_ablation)
    with modal.enable_output(), app.run():
        for kind, width, *items in remote.remote_gen(
            args.widths,
            args.lr,
            args.warmup,
            args.steps,
            args.resume_steps,
            bool(args.replay_model),
            args.normalize_exchange,
        ):
            if kind == "finished":
                if items[0]:
                    raise RuntimeError(f"Failed stages: {items[0]}")
                complete = True
                continue
            folder = folders[width]
            folder.mkdir(exist_ok=True)
            if kind == "progress":
                for name, data in zip(
                    ("settings.json", "history.jsonl", "dashboard_rates.json"),
                    items,
                    strict=True,
                ):
                    write_atomic(folder / name, data)
                print(
                    "Published",
                    width,
                    json.loads(items[1].splitlines()[-1]),
                    flush=True,
                )
            elif kind in ("evaluating", "failed"):
                print(kind, width, items, flush=True)
            else:
                name, data = items
                if name not in RESULTS and name != "replay.json":
                    raise ValueError("Unknown result")
                dest = folder / name
                tmp = folder / (name + ".part")
                if kind == "table":
                    write_atomic(dest, data)
                    print("Received", width, name, flush=True)
                elif kind == "chunk":
                    with tmp.open("ab") as f:
                        f.write(data)
                elif kind == "end":
                    with tmp.open("rb") as f:
                        if hashlib.file_digest(f, "sha256").hexdigest() != data:
                            raise ValueError(f"Checksum mismatch for {name}")
                    tmp.replace(dest)
                    print("Verified", width, name, flush=True)
                else:
                    raise ValueError("Bad stream")
    if not complete or not all(
        (folder / name).is_file() for folder in folders.values() for name in RESULTS
    ):
        raise RuntimeError("Incomplete result transfer")


if __name__ == "__main__":
    main()
