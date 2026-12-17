"""Fetch only the public files needed for the selected workflow."""

import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from experiments.rare_arc.qwen import native
from experiments.qwen_prefix_math import data

REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
QWEN = f"https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/{REVISION}"
CHECKPOINTS = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
DIGESTS = json.loads(native.INPUTS.read_text())


def verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the setup command first.")
    if native.sha(path) != expected:
        raise ValueError(
            f"Checksum mismatch for {path}. Move it aside before retrying."
        )


def fetch(url, dest, expected, verify_only):
    if dest.exists() or verify_only:
        verify(dest, expected)
    else:
        print("Downloading", dest, flush=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            part = Path(tmp) / dest.name
            with urlopen(url, timeout=120) as src, part.open("xb") as out:
                copyfileobj(src, out, 2**20)
            verify(part, expected)
            part.replace(dest)
    print("Verified", dest, flush=True)


def checkpoint(arm, root, verify_only=False):
    name = arm + ".safetensors"
    if not (root / name).is_file():
        raise FileNotFoundError(
            f"Local estimator required at {root/name}. Use rate-estimator lookup for public forecasts."
        )
    verify(root / name, CHECKPOINTS[arm]["sha256"])
    print("Verified", root / name, flush=True)
    fetch(
        f"{QWEN}/{native.SHARD}",
        root / "qwen" / native.SHARD,
        DIGESTS["qwen/" + native.SHARD],
        verify_only,
    )


def math_assets(verify_only=False):
    for key, digest in DIGESTS.items():
        fetch(f"{QWEN}/{Path(key).name}", Path("data") / key, digest, verify_only)
    for split, digest in data.SHA256.items():
        url = (
            f"{data.SOURCE}/resolve/{data.REVISION}/data/{split}-00000-of-00001.parquet"
        )
        fetch(url, data.OUT / f"{split}.parquet", digest, verify_only)
    if not verify_only:
        data.build(data.OUT, data.TOKENIZER)
    verify(data.OUT / "problems.jsonl", data.PROBLEMS_SHA)
    print("Verified", data.OUT / "problems.jsonl")
