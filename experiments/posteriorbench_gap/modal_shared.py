"""Shared Modal image and paths for the Qwen mirror and intervention jobs."""

import json
from pathlib import Path
import os

import modal


ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("RATE_DATA", "data")).resolve()
OUT = ROOT / "artifacts/posteriorbench-gap-wc0055-v1"
BASE = "prefix-prism/posteriorbench-gap/"
VOLUME = modal.Volume.from_name(
    os.environ.get("RATE_VOLUME", "rate-estimator-runs"), create_if_missing=False
)


def make_image(*, data=DATA):
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch==2.8.0", "numpy==2.2.6")
        .pip_install("transformers==5.13.1", "safetensors==0.8.0")
    )
    files = [
        "experiments/__init__.py",
        "experiments/qwen_operator/__init__.py",
        "experiments/qwen_operator/panel.py",
        "experiments/posteriorbench_gap/material.py",
        "experiments/posteriorbench_gap/input_digests.json",
    ]
    for name in (
        "__init__",
        "model",
        "prepare",
        "sampled",
        "sampled_eval",
        "fixed_masks",
        "multiprompt",
        "training_speed",
    ):
        files.append(f"experiments/posteriorbench_gap/{name}.py")
    for name in files:
        image = image.add_local_file(ROOT / name, "/root/" + name)
    for name in (
        "config.json",
        "model.safetensors.index.json",
        "model.safetensors-00001-of-00001.safetensors",
    ):
        image = image.add_local_file(data / "qwen" / name, "/data/qwen/" + name)
    prompts = json.loads(
        Path(__file__).with_name("reference_schedule.json").read_text()
    )["settings"]["prompts"]
    for pid in prompts:
        name = "posteriorbench-native-4096-v1/" + pid + ".pt"
        image = image.add_local_file(data / name, "/data/" + name)
    return image
