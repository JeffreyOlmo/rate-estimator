"""Predict behavior rates conditional on an entire supplied token prefix."""

import argparse
import json
from pathlib import Path

import torch

from .behavior import predict
from .data import Decoder
from .model import RateEstimator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prefix", type=Path, help="JSON list of prefix token IDs")
    parser.add_argument(
        "--recorded",
        type=Path,
        help="safetensors with activations [1,time,layer,width]",
    )
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    inputs = json.loads((args.checkpoint.parent / "manifest.json").read_text())[
        "inputs"
    ]
    behavior = state.get("behavior")
    if not behavior or behavior != inputs.get("behavior"):
        parser.error("Expected a behavior checkpoint and its matching run manifest")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RateEstimator.from_checkpoint(state, device)
    subject = Decoder(inputs["subject"], device)
    source = (
        None
        if inputs["pretrainer"] == "recorded"
        else Decoder(inputs["pretrainer"], device)
    )
    recorded = None
    if args.recorded:
        from safetensors.torch import load_file

        recorded = load_file(args.recorded)["activations"]
    result = predict(
        model, source, subject, json.loads(args.prefix.read_text()), behavior, recorded
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
