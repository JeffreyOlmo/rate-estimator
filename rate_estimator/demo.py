"""Run masked training, direct scoring and posterior inference locally on a finite subject."""

import argparse
import json
from pathlib import Path
import torch

from experiments.posteriorbench_gap.model import Estimator
from experiments.posteriorbench_gap.score import score
from experiments.posteriorbench_gap.train import fit, load_bank


def make_bank():
    # Uniform two-bit prompts. First output is parity, second is the first bit.
    x = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    ids = torch.column_stack((x, x[:, 0] ^ x[:, 1], x[:, 0]))
    embedding = torch.nn.functional.one_hot(ids, 2).float()
    tape = torch.stack([embedding, embedding.cumsum(1)], 1)
    # Independent draw IDs. Repeated prompts retain their empirical weight.
    splits = {}
    offset = 0
    for name, repeats in zip(("discovery", "train", "dev", "test"), (2, 32, 4, 4)):
        keys = torch.arange(4).repeat(repeats)
        splits[name] = torch.column_stack((torch.arange(len(keys)) + offset, keys))
        offset += len(keys)
    meta = dict(prompt_id="parity", prompt=[0], n=2, m=2, vocab=2)
    return dict(tokens=ids, tape=tape, splits=splits, meta=meta)


@torch.no_grad()
def inspect(run):
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    model = Estimator.restore(state)
    # Given parity 1 and first bit 0, the only possible input is 01.
    ids = torch.tensor([[0, 1, 1, 0]])
    mask = torch.tensor([[True, True, False, False]])
    factors = []
    for i in range(2):
        h = model(ids, mask)[:, i]
        factors.append(model.head.logp(h, ids[:, i]).double())
        mask[:, i] = False
    return {
        "output_10": score(run / "best.pt", [1, 0])["rate"],
        "exact_output_10": 0.25,
        "input_01_given_output_10": float(sum(factors).exp()),
        "exact_posterior": 1.0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/demo"))
    p.add_argument("--steps", type=int, default=1024)
    args = p.parse_args()
    if args.steps < 1:
        p.error("Use at least one training step")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    bank = args.out / "bank.pt"
    torch.save(make_bank(), bank)
    run = args.out / "fit"
    fit(
        load_bank(bank),
        run,
        steps=args.steps,
        batch=16,
        lr=0.003,
        depth=2,
        seed=6157,
        mode="permutation",
        no_native=False,
        device="cpu",
        width=16,
        interval=min(64, args.steps),
        normalize_exchange=True,
    )
    print(json.dumps(inspect(run), indent=2))
