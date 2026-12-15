"""Recompute the disruption comparison locally from full held-out marginals."""

import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import os
import numpy as np
from safetensors.numpy import load_file
from experiments.posteriorbench_gap.multiprompt import corpus

OUT = Path(__file__).resolve().parents[2] / "artifacts/qwen-rate-edit-20261215"
ROOT = OUT / "natural"


@lru_cache(maxsize=15)
def test_rows(pid):
    bank = corpus(Path(os.environ.get("RATE_DATA", "data")).resolve(), pid)
    return bank["tokens"][bank["splits"]["test"][:, 1]].numpy()


def context_index(meta):
    """Recreate the test cuts to separate contexts which can directly score targets."""
    rng = np.random.default_rng(meta["seed"] + 1)
    on_path = []
    for pid in meta["prompts"]:
        bank = test_rows(pid)
        responses = bank[rng.choice(len(bank), 128, replace=False)]
        cuts = np.r_[rng.integers(2, 5, 64), rng.integers(5, 50, 64)]
        prefix = meta["prefix"]
        match = []
        for row, k in zip(responses, cuts):
            match.append(
                meta["prompt"] in (None, pid)
                and k - 2 <= len(prefix)
                and row[2:k].tolist() == prefix[: k - 2]
            )
        on_path.append(match)
    return np.array(on_path)


def read(name, neighbors=None):
    directory = ROOT / name
    meta = json.loads((directory / "result.json").read_text())
    original = json.loads((OUT / "result/result.json").read_text())
    assert meta["original_sha256"] == original["original_fp32_sha256"]
    patch = load_file(directory / "edited.safetensors")[original["key"]]
    assert hashlib.sha256(patch.tobytes()).hexdigest() == meta["edited_sha256"]
    with np.load(directory / "measures.npz") as f:
        dist = f["marginal"]
        drift = f["drift"].astype(float).reshape(15, 128, 4, 2)
    assert np.isfinite(drift).all() and np.min(drift) > -1e-10
    assert dist.shape == (5, 248320) and np.isfinite(dist).all() and np.min(dist) >= 0
    tails = meta["tails"]
    rates = np.c_[dist[:, tails], dist.sum(1)]
    np.testing.assert_allclose(rates, meta["heldout"]["rates"], rtol=1e-6, atol=0)
    if name == "common":
        x = original["replay"]
        n = sum(p["n"] for p in x.values())
        expected = np.stack(
            [
                sum(np.array(p[t]) * p["n"] for p in x.values()) / n
                for t in ["before", "after"]
            ]
        )
    else:
        x = json.loads((OUT / "rare/result.json").read_text())["cases"][name]
        n = x["n"]
        expected = np.array([x["before"], x["after"]])
    assert n == meta["heldout"]["n"]
    np.testing.assert_allclose(rates[:2], expected, rtol=0.003, atol=0)
    training = np.array(meta["training"]["training"])
    assert abs(np.log(training[2:, :2] / training[1, :2])).max() < 0.003
    assert abs(np.log(training[3:, 2:] / training[0, 2:])).max() < 0.003
    non = np.ones(dist.shape[1], bool)
    non[tails] = False
    others = dist[:, non]
    # Select the same 1,000 siblings by the original model alone.
    top = np.argsort(others[0])[-1000:]
    errors = np.abs(np.log(others[:, top] / others[0, top]))
    scaled = others / others.sum(1, keepdims=True)
    arms = meta["arms"]
    if neighbors is not None:
        for token in np.where(non)[0][top[::-1]]:
            neighbors.append(
                (name, meta["prefix"] + [int(token)], dist[:, token].copy())
            )
    path = context_index(meta)
    assert not path[:, 64:].any()
    scores = []
    for i, arm in enumerate(arms[1:], 1):
        ref = drift[:, :, i - 1, :]
        kl, tv = ref.mean((0, 1))
        # Compare the same histories, holding the 15 prompt weights and
        # the equal mix of early and late prediction positions fixed.
        paired = drift[:, :, arms.index("protected") - 1, :] - ref
        strata = paired.reshape(30, 64, 2)
        paired_se = np.sqrt(strata.var(axis=1, ddof=1).sum(axis=0) / 64) / 30
        early, late = [a.mean() for a in np.split(ref[:, :, 0], 2, axis=1)]
        factors = rates[i] / rates[0]
        scores.append(
            dict(
                case=name,
                method=arm,
                rows=n,
                raise_factor=factors[0],
                lower_factor=factors[1],
                contrast=np.log(factors[0] / factors[1]),
                control=factors[2],
                prefix=factors[3],
                kl=kl,
                tv=tv,
                kl_reduction_vs_protected=paired[:, :, 0].mean(),
                kl_reduction_se=paired_se[0],
                tv_reduction_vs_protected=paired[:, :, 1].mean(),
                tv_reduction_se=paired_se[1],
                kl_early=early,
                kl_late=late,
                off_path_n=int((~path).sum()),
                kl_off_path=ref[~path, 0].mean(),
                tv_off_path=ref[~path, 1].mean(),
                top1000_mean_abs_log=errors[i].mean(),
                top1000_p95_abs_log=np.quantile(errors[i], 0.95),
                top1000_over_10pct=int(
                    (abs(others[i, top] / others[0, top] - 1) > 0.1).sum()
                ),
                top1000_max_abs_log=errors[i].max(),
                sibling_relative_l1=abs(others[i] - others[0]).sum() / others[0].sum(),
                sibling_mass_factor=others[i].sum() / others[0].sum(),
                sibling_tv=0.5 * abs(scaled[i] - scaled[0]).sum(),
                relative_edit_norm=meta["training"]["norm"][i],
            )
        )
    kls = drift[:, :, :, 0].mean(1)
    print(
        name,
        n,
        "prompts with lower KL than archived / plain / protected",
        (kls[:, -1:] < kls[:, :3]).sum(0),
        "max replication error",
        abs(rates[:2] / expected - 1).max(),
    )
    for r in scores:
        print(r["method"], " ".join(f"{r[k]:.6g}" for k in list(r)[3:]))
    return scores


def main():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(
        str(Path(os.environ.get("RATE_DATA", "data")) / "qwen/tokenizer.json")
    )
    neighbors = []
    rows = [
        row
        for case in ("tools", "phones", "stress", "common")
        for row in read(case, neighbors)
    ]
    with (ROOT / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT / "neighbors.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "token_ids",
                "completion",
                "before",
                "archived_factor",
                "plain_factor",
                "protected_factor",
                "natural_factor",
            ]
        )
        for name, ids, v in neighbors:
            writer.writerow(
                [
                    name,
                    " ".join(map(str, ids)),
                    tokenizer.decode(ids, skip_special_tokens=False),
                    v[0],
                    *(v[1:] / v[0]),
                ]
            )


if __name__ == "__main__":
    main()
