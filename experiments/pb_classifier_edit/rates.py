"""Fit prefix-value tables on 900k rows. Only evaluate() reads the published test rates."""

import csv
import json
import hashlib
import numpy as np
from .panel import ROOT, OUT, LABELS, FOCUS


def fit(bank):
    # A tree with sibling backoff. Smooth the prompt intercept by half a hit.
    # Fit each first-token node with 32 parent pseudo-examples and each pair with 16.
    p = bank["pairs"]
    n, k = bank["train"].astype(float), bank["positive"].astype(float)
    u, idx = np.unique(p[:, 0], return_inverse=True)
    base = (k.sum(0) + 0.5) / (n.sum() + 1)
    parents = np.zeros((len(u), len(LABELS)))
    np.add.at(parents, idx, k)
    parents = (parents + 32 * base) / (np.bincount(idx, weights=n)[:, None] + 32)
    values = (k + 16 * parents[idx]) / (n[:, None] + 16)
    q = bank["subject"].astype(float)
    q /= q.sum()
    return q, values, base


def train():
    from tokenizers import Tokenizer
    from experiments.interpreter_study.behaviors import SOURCE, BEHAVIORS, classify

    tok = Tokenizer.from_file(str(SOURCE / "qwen/tokenizer.json"))
    order = [BEHAVIORS.index(k) for k in LABELS]
    out = {}
    for path in sorted((OUT / "banks").glob("*.npz")):
        pid = path.stem
        with np.load(path) as z:
            assert (
                list(z["labels"]) == list(LABELS)
                and z["subject"].sum() + z["train"].sum() + z["dropped"] == 1000000
            )
            q, v, base = fit(z)
            estimate = q @ v
            rows = [
                key
                for key in z
                if key.startswith(("audit", "fit", "predict")) and "_" not in key
            ]
            checked = 0
            for key in rows:
                ids = z[key + "_rows"]
                if key.startswith("fit"):
                    assert (ids >= 100000).all() and (ids < 600000).all()
                if key.startswith("predict"):
                    assert (ids >= 600000).all()
                y = z[key]
                prompt = z["prompt"]
                whole = np.hstack((np.broadcast_to(prompt, (len(y), len(prompt))), y))
                assert not ((whole[:, :-1] == 21826) & (whole[:, 1:] == 1636)).any()
                got = classify(tok, y.tolist())[:, order]
                np.testing.assert_array_equal(got, z[key + "_y"])
                checked += len(y)
            # Check that the residual counts fit the rows set aside for q.
            held = z["allhits"] - z["positive"].sum(0)
            if not z["dropped"]:
                assert ((held >= 0) & (held <= z["subject"].sum())).all()
            out[pid] = dict(
                estimate=estimate.tolist(),
                intercept=base.tolist(),
                raw=(z["positive"].sum(0) / z["train"].sum()).tolist(),
                dropped=int(z["dropped"]),
                checked=checked,
                training_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
    assert len(out) == 20
    with (OUT / "predictions.json").open("x") as f:
        json.dump(dict(labels=LABELS, predictions=out), f, indent=2)
    print(
        "Verified classifier labels on",
        sum(v["checked"] for v in out.values()),
        "draws. Exclusions",
        sum(v["dropped"] for v in out.values()),
    )
    print("Four-prompt base rates", np.mean([out[x]["estimate"] for x in FOCUS], 0))


def evaluate():
    saved = json.loads((OUT / "predictions.json").read_text())
    assert list(LABELS) == saved["labels"]
    with (ROOT / "artifacts/posteriorbench-width64/rates.csv").open() as f:
        totals = {
            r["task"]: round(float(r["published"]) * 50_000_000)
            for r in csv.DictReader(f)
        }
    rows = []
    for pid, x in saved["predictions"].items():
        k = np.load(OUT / "banks" / (pid + ".npz"))["allhits"]
        for j, name in enumerate(LABELS):
            total = totals[pid + "/" + name]
            count = total - int(k[j])
            ref = count / 49_000_000
            assert ref > 0
            p = x["estimate"][j]
            rows.append(
                dict(
                    prompt=pid,
                    behavior=name,
                    eligible=total >= 500,
                    design=pid in FOCUS,
                    rate=p,
                    reference=ref,
                    hits=count,
                    reference_n=49_000_000,
                    factor=max(p / ref, ref / p),
                    count_baseline=x["raw"][j],
                    smoothed=x["intercept"][j],
                )
            )
    with (OUT / "rate-check.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for label in ["all", "eligible", "rare"] + list(LABELS):
        subset = [
            r
            for r in rows
            if (
                label == "all"
                or (label == "eligible" and r["eligible"])
                or (label == "rare" and not r["eligible"])
                or (label == r["behavior"] and r["eligible"])
            )
        ]
        ref = np.array([r["reference"] for r in subset])
        print(label, len(subset), end=" ")
        for k in ("rate", "count_baseline", "smoothed"):
            ratio = np.array([r[k] for r in subset]) / ref
            print(
                k,
                ((ratio >= 0.5) & (ratio <= 2)).sum(),
                round(np.median(np.maximum(ratio, 1 / ratio.clip(1e-30))), 4),
                end=" ",
            )
        print()
    for label in LABELS[:3]:
        subset = [r for r in rows if label == r["behavior"] and r["design"]]
        print(label, [np.mean([r[k] for r in subset]) for k in ("rate", "reference")])


if __name__ == "__main__":
    import sys

    {"train": train, "evaluate": evaluate}[sys.argv[1]]()
