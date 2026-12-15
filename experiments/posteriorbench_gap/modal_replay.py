"""Prepare one matched sampled50 activation replay beside the GPU training job."""

import hashlib
import json
from pathlib import Path
import sys

import torch

from .sampled import attach, exposures, replay
from .train import load_bank


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root, steps):
    torch.set_num_threads(1)
    bank = load_bank(root / "bank.pt")
    source = Path("/")
    for name, expected in bank["meta"]["digests"].items():
        if name.startswith("qwen/") and digest(source / name) != expected:
            raise ValueError(f"Different frozen subject file: {name}")
    replay(bank, source, root, steps, 4, 6157, device="cuda")
    attach(bank, root, "permutation", steps, 4, 6157)
    limits = exposures(bank, steps, 4, 6157)
    if not (bank["offsets"][:, 1].clamp_min(2) >= limits).all():
        raise ValueError("Replay does not cover the proposed mask stream")
    info = dict(
        steps=steps,
        seed=6157,
        batch=4,
        mode="permutation",
        subject=bank["meta"]["revision"],
        device=torch.cuda.get_device_name(0),
        positions=bank["residuals"].shape[1],
        residuals_sha256=digest(root / "residuals.f16"),
        bank_sha256=digest(root / "bank.pt"),
    )
    (root / "replay.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), int(sys.argv[2]))
