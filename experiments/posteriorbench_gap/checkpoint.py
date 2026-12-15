"""Download and verify the published width-1024 estimator, without Qwen or Modal."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from safetensors.torch import load_file

MANIFEST = json.loads(Path(__file__).with_name("mirror_76288.json").read_text())
URL = "https://github.com/JeffreyOlmo/rate-estimator/releases/download/mirror-w1024-step-76288/"
DEFAULT = Path("runs/mirror")


def verify(path, item):
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Incomplete shard: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")


def download(folder=DEFAULT, *, verify_only=False):
    folder = Path(folder)
    if any((folder / name).exists() for name in ("cursor.json", "best.pt")):
        raise ValueError("Choose a separate directory from your training run")
    if not verify_only:
        folder.mkdir(parents=True, exist_ok=True)
    for item in MANIFEST["files"]:
        path = folder / item["name"]
        if path.exists() or verify_only:
            verify(path, item)
        else:
            print(f"Downloading {path.name} ({item['size'] / 1e6:.1f} MB)", flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                part = Path(tmp) / path.name
                with urlopen(URL + path.name, timeout=120) as response, part.open(
                    "xb"
                ) as out:
                    shutil.copyfileobj(response, out, length=2**20)
                verify(part, item)
                part.replace(path)
        print("Verified", path, flush=True)
    return folder


def snapshot(folder):
    weights = {}
    for item in MANIFEST["files"]:
        path = Path(folder) / item["name"]
        verify(path, item)
        tensors = load_file(path, device="cpu")
        if weights.keys() & tensors.keys():
            raise ValueError("Repeated parameter in checkpoint shards")
        weights.update(tensors)
    return dict(**MANIFEST, weights=weights)


def load_mirror(prompt, folder=DEFAULT, device="cpu"):
    """Load the published model once for multiple queries."""
    from .multiprompt import PromptEstimator

    if prompt not in MANIFEST["prompts"]:
        raise ValueError("Choose a prompt from " + ", ".join(MANIFEST["prompts"]))
    return PromptEstimator.from_snapshot(snapshot(folder), prompt, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    download(args.out, verify_only=args.verify_only)
    print("Step", MANIFEST["step"], "prompts", " ".join(MANIFEST["prompts"]))
