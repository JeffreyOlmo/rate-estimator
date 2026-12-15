"""Metrics, provenance and atomic output for the isolated study."""

import hashlib
import json
from pathlib import Path
import time
import torch

PAIR = (21826, 1636)


def validate_backward(model, ordinary, replay):
    """Compare the first captured update to the identical eager minibatch."""
    model.zero_grad(set_to_none=True)
    target = ordinary()
    saved = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
    value = replay()
    torch.testing.assert_close(value, target, rtol=1.0e-5, atol=2.0e-5)
    differences = []
    for p, g in zip(model.parameters(), saved, strict=True):
        if g is None:
            assert p.grad is None
            continue
        differences.append((p.grad - g).abs().max())
        torch.testing.assert_close(p.grad, g, rtol=5.0e-4, atol=5.0e-5)
    return value, dict(
        max_gradient_difference=float(torch.stack(differences).max()),
        max_loss_difference=float((value - target).abs().max()),
    )


def save_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def save_pt(path, data):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def readpt(path, device="cpu"):
    return torch.load(path, weights_only=True, map_location=device)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_manifest(folder, stage, parameters):
    parent = Path(__file__).resolve().parent
    files = sorted(parent.glob("*.py")) + [
        parent.parent / "posteriorbench_gap/model.py"
    ]
    (folder / "source").mkdir()
    for f in files:
        (
            folder / "source" / ("parent_" + f.name if f.parent != parent else f.name)
        ).write_bytes(f.read_bytes())
    save_json(
        folder / "manifest.json",
        dict(
            stage=stage,
            config=parameters,
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            started=int(time.time()),
            sources={str(f): sha(f) for f in files},
        ),
    )


def safe(rows, pair=PAIR):
    return ~((rows[:, :-1] == pair[0]) & (rows[:, 1:] == pair[1])).any(1)


def generator(seed, device="cuda"):
    return torch.Generator(device=device).manual_seed(seed)
