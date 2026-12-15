"""Read-only audit of saved wc_0055 models. Run as a module from the project root."""

import hashlib
import json
import math
from pathlib import Path

import torch

from experiments.posteriorbench_gap.conditioning import distribution
from experiments.posteriorbench_gap.model import Estimator
from experiments.posteriorbench_gap.prepare import check_bank
from experiments.posteriorbench_gap.train import load_bank

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/posteriorbench-gap-wc0055-v1"
RUNS = (
    "sampled50-permutation/permutation-w64-2048",
    "sampled50-permutation/permutation-w256-2048",
    "sampled50-permutation-8192/permutation-w256-8192",
)


def predict(model, target, reveal=None, values=None):
    """No peers or native tape. Position zero is always hidden here."""
    if reveal is None:
        assert values is None
        values = torch.zeros(1, dtype=torch.long)
    else:
        assert reveal > 0 and reveal != target
    chunks = []
    for part in values.split(8):
        ids = torch.zeros(len(part), model.cfg.length, dtype=torch.long)
        mask = torch.ones_like(ids, dtype=torch.bool)
        if reveal is not None:
            ids[:, reveal] = part
            mask[:, reveal] = False
        chunks.append(distribution(model.head, model(ids, mask)[:, target]))
    result = torch.cat(chunks)
    assert (result >= 0).all() and (result.sum(1) - 1).abs().max() < 1e-11
    return result


def square(model, i, j, k=64):
    """Audit top marginal tokens plus one shared bucket for all other pairs."""
    a, b = predict(model, i)[0], predict(model, j)[0]
    ai, bj = a.topk(k).indices, b.topk(k).indices
    ab = a[ai, None] * predict(model, j, i, ai)
    ba = b[bj, None] * predict(model, i, j, bj)
    left, right = ab[:, bj], ba[:, ai].T
    gap = left - right
    row, col = divmod(int(gap.abs().argmax()), k)

    def coarsen(p):
        tail = 1 - p.sum()
        assert tail >= 0
        return torch.cat([p.flatten(), tail.reshape(1)])

    forward, reverse = coarsen(left), coarsen(right)

    # In a tower, the remaining unqueried rows can only add mass.
    def tower(part, marginal):
        return float((part.sum(0) - marginal).clamp_min(0).sum())

    return dict(
        k=k,
        top_pair_mass=[float(left.sum()), float(right.sum())],
        tv_lower=float((forward - reverse).abs().sum() / 2),
        mean_kl_floor_nats=-math.log(float((forward * reverse).sqrt().sum())),
        tower_tv_lower=[tower(ab, b), tower(ba, a)],
        witness=[int(ai[row]), int(bj[col])],
        witness_joint_probabilities=[float(left[row, col]), float(right[row, col])],
    )


def first_token(model, test):
    """Uniform questions over *all* vocabulary IDs. Integrate the test histogram."""
    x, y = test[:, 1], test[:, 2]
    vocab = model.cfg.vocab
    f = predict(model, 2)[0]
    blind = predict(model, 1)[0]
    p = y.bincount(minlength=vocab).double() / len(y)
    prior = x.bincount(minlength=vocab).double() / len(x)
    err = float((f - p).square().sum())
    v = float((p * (1 - p)).sum())
    # A_y(x) = P_test(X2=x,Y1=y). Only positive cells enter sum A^2 / B.
    pairs, counts = torch.stack([y, x], 1).unique(dim=0, return_counts=True)
    events, index = pairs[:, 0].unique(return_inverse=True)
    x_ids = pairs[:, 1]
    rows = torch.empty(len(pairs), dtype=torch.float64)
    for batch in torch.arange(len(events)).split(8):
        choose = (index >= batch[0]) & (index <= batch[-1])
        pred = predict(model, 1, 2, events[batch])
        rows[choose] = pred[index[choose] - batch[0], x_ids[choose]]
    joint = counts.double() / len(y)

    def penalty(b):
        assert (b > 0).all()
        return float((joint.square() / b).sum() - p.square().sum())

    raw = penalty(rows)
    mixed = penalty(0.9 * rows + 0.1 * prior[x_ids])
    return dict(
        positive_tokens=len(events),
        variance_sum=v,
        forward_squared_error_sum=err,
        forward_break_even_draws=v / err,
        forward_tv=float((p - f).abs().sum() / 2),
        zero_frequency_squared_error=float(f[p == 0].square().sum()),
        raw_inverse_penalty=raw,
        raw_blind_penalty=penalty(blind[x_ids]),
        prior_penalty=penalty(prior[x_ids]),
        mixed_inverse_penalty=mixed,
        mixed_blind_penalty=penalty(0.9 * blind[x_ids] + 0.1 * prior[x_ids]),
        mixed_bound_break_even_draws=v / (err + mixed),
    )


@torch.inference_mode()
def audit(run):
    path = BASE / run / "best.pt"
    bank = load_bank(path.parents[1] / "bank.pt")
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    check_bank(bank, snapshot)
    model = Estimator.restore(snapshot)
    assert (model.cfg.inputs, model.cfg.outputs) == (2, 48)
    test = bank["tokens"][bank["splits"]["test"][:, 1]]
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    return dict(
        run=run,
        step=snapshot["step"],
        sha256=digest,
        width=model.cfg.width,
        prompt=bank["meta"]["prompt_id"],
        test_rows=len(test),
        vocab=model.cfg.vocab,
        x2_y1=square(model, 1, 2),
        y1_y2=square(model, 2, 3),
        first_token=first_token(model, test),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps([audit(run) for run in RUNS], indent=2, allow_nan=False))
