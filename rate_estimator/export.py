"""Export fitted estimators from the original archive, omitting raw training data."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from experiments.checkpoint_grid.large_fit import restore, load
from experiments.rare_arc.qwen.native import sha


@torch.inference_mode()
def export(source, qwen, out):
    out.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((source / "metrics.json").read_text())
    manifest = {}
    for record in metrics["training"]:
        arm = record["arm"]
        checkpoint = source / f"{arm}.pt"
        if sha(checkpoint) != record["sha256"]:
            raise ValueError(f"Unexpected snapshot for {arm}")
        state = load(checkpoint)
        net, h = restore(source, arm, qwen)
        weights = dict(net.state_dict())
        for i, (key, value) in enumerate(net.memory(h)):
            weights[f"keys.{i}"] = key.contiguous()
            weights[f"values.{i}"] = value.contiguous()
        dest = out / f"{arm}.safetensors"
        save_file(weights, dest)
        manifest[arm] = dict(
            sha256=sha(dest),
            bytes=dest.stat().st_size,
            **{key: state[key] for key in ("tower", "model", "step", "clock_scale")},
        )
        del net, h, state, weights
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--qwen", type=Path, default=Path("data/qwen"))
    parser.add_argument("--out", type=Path, default=Path("runs/export"))
    torch.set_num_threads(2)
    export(**vars(parser.parse_args()))
