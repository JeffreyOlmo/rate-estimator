"""Independently recompute rates from the per-pair saved likelihoods, without Modal."""

from pathlib import Path
import csv
import json

import numpy as np


BASE = Path(__file__).resolve().parents[2] / "artifacts"
OUT = BASE / "qwen-rate-edit-20261215"
REFERENCE = BASE / "posteriorbench-gap-wc0055-v1/.calibration/posteriorbench-21m"
TEXT = [" a structured", " a comprehensive", " a simple", " a"]


def summarize():
    manifest = json.loads((OUT / "result/result.json").read_text())
    data = manifest["replay"]
    ref = json.loads((REFERENCE / "dashboard_rates.json").read_text())["population"]
    assert ref["draws"] == 20888773 and set(data) == set(ref["counts"])
    assert manifest["targets"] == [[264, 31838], [264, 15352], [264, 4145], [264]]
    records = []
    n = sum(d["n"] for d in data.values())
    assert n == ref["draws"]
    with np.load(OUT / "result/logp.npz") as archive:
        for pid, d in data.items():
            with np.load(OUT / "panel" / (pid + ".npz")) as inputs:
                freq = inputs["count"].astype(float)
                assert (
                    len(freq) == d["pairs"]
                    and freq.sum() == d["n"] == ref["lengths"][pid]
                )
                assert np.array_equal(inputs["hits"].sum(0), d["hits"])
                assert (inputs["hits"][:, :3].sum(1) <= inputs["hits"][:, 3]).all()
                for event, k in zip(manifest["targets"], d["hits"]):
                    key = " ".join(map(str, event))
                    assert ref["counts"][pid].get(key, k) == k
            probs = np.exp(archive[pid].astype(float))
            assert probs.shape == (d["pairs"], 2, 5) and np.all(
                (probs > 0) & (probs <= 1)
            )
            assert (probs[:, :, :3].sum(2) <= probs[:, :, 3] + 1e-7).all()
            calc = np.einsum("n,nij->ij", freq / freq.sum(), probs[:, :, :4])
            assert np.allclose(calc, [d["before"], d["after"]], rtol=3e-6, atol=1e-12)
            assert np.allclose(probs[:, :, 4].sum(0), d["mass"], rtol=3e-6)
    for group, keys in [("pooled", list(data))] + [(pid, [pid]) for pid in data]:
        total = sum(data[p]["n"] for p in keys)

        def avg(field):
            return sum(np.array(data[p][field]) * data[p]["n"] / total for p in keys)

        observed = sum(np.array(data[p]["hits"]) for p in keys)
        b, a = avg("before"), avg("after")
        se = np.sqrt(
            sum(
                (np.array(data[p]["paired_se"]) * data[p]["n"] / total) ** 2
                for p in keys
            )
        )
        for i, t in enumerate(TEXT):
            records.append(
                dict(
                    group=group,
                    ngram=t,
                    n=total,
                    hits=observed[i],
                    recorded=observed[i] / total,
                    before=b[i],
                    after=a[i],
                    factor=a[i] / b[i],
                    log_change=np.log(a[i] / b[i]),
                    difference=a[i] - b[i],
                    paired_se=se[i],
                )
            )
    with (OUT / "rates.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for row in records[:4]:
        print(
            row["ngram"],
            *[
                f"{row[k]:.9g}"
                for k in (
                    "recorded",
                    "before",
                    "after",
                    "factor",
                    "log_change",
                    "paired_se",
                )
            ],
        )
    print("Pairs", sum(d["pairs"] for d in data.values()))
    print("Model mass", np.mean([d["mass"] for d in data.values()], axis=0))
    print(
        "Model weighted", np.mean([d["model_weighted"] for d in data.values()], axis=0)
    )
    print(
        "Changes by prompt",
        [
            (t, sum(r["factor"] > 1 for r in records[4:] if r["ngram"] == t))
            for t in TEXT
        ],
    )
    print(manifest["training"])


if __name__ == "__main__":
    summarize()
