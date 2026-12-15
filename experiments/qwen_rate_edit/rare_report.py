"""Check all saved tensors and independently summarize the paired rare-event replay."""

import csv
import hashlib
import json
from pathlib import Path
import os

import numpy as np
from safetensors.torch import load_file

from experiments.posteriorbench_gap.multiprompt import corpus


def main():
    root = Path(__file__).resolve().parents[2] / "artifacts"
    data = root / "qwen-rate-edit-20261215"
    dest = data / "rare"
    prior = json.loads((data / "result/result.json").read_text())
    info = json.loads((dest / "result.json").read_text())
    assert prior["original_fp32_sha256"] == info["original_sha256"]
    ref = (
        root
        / "posteriorbench-gap-wc0055-v1/.calibration/posteriorbench-21m/dashboard_rates.json"
    )
    archive = json.loads(ref.read_text())["population"]
    rows = []
    with np.load(dest / "logp.npz") as saved:
        for key, row in info["cases"].items():
            pid = row["prompt"]
            weight = load_file(dest / (key + ".safetensors"))[prior["key"]]
            assert (
                hashlib.sha256(weight.numpy().tobytes()).hexdigest()
                == row["edited_sha256"]
            )
            bank = corpus(Path(os.environ.get("RATE_DATA", "data")).resolve(), pid)
            train = bank["tokens"][bank["splits"]["train"][:, 1]].numpy()
            support = set(map(tuple, train[:, :2]))
            with np.load(data / "panel" / (pid + ".npz")) as p:
                freq = p["count"].astype(float)
                unseen = np.array([tuple(x) not in support for x in p["pairs"]])
            n = int(freq.sum())
            assert n == row["n"] == archive["lengths"][pid]
            v = np.exp(saved[key])
            assert v.shape == (len(freq), 2, 4) and (v > 0).all() and (v <= 1).all()
            b, a = np.einsum("n,nij->ij", freq / n, v)
            np.testing.assert_allclose(b, row["before"], atol=0)
            np.testing.assert_allclose(a, row["after"], atol=0)
            # Delta method for the conditional log-ratio under repeated input samples.
            centered = v[:, 1] / a - v[:, 0] / b
            se = np.sqrt((freq @ centered**2) / (n * (n - 1)))
            missing = np.einsum("n,nj->j", freq[unseen] / n, v[unseen, 0]) / b

            def ratio(group):
                old, new = np.einsum("n,nij->ij", freq[group], v[group])
                return new / old

            seen_gain, unseen_gain = ratio(~unseen), ratio(unseen)
            for j, ids in enumerate(row["targets"]):
                hit = archive["counts"][pid].get(" ".join(map(str, ids)))
                train_y = int((train[:, 2 : 2 + len(ids)] == ids).all(1).sum())
                if j < 2:
                    assert train_y == row["train_hits"][j]
                name = row["labels"][j] if j < 3 else row["labels"][0].rsplit(" ", 1)[0]
                r = dict(
                    case=key,
                    prompt=pid,
                    query=name,
                    role=["up", "down", "control", "prefix"][j],
                    n=n,
                    train_hits=train_y,
                    recorded_hits=hit,
                    before=b[j],
                    after=a[j],
                    factor=a[j] / b[j],
                    log_change=np.log(a[j] / b[j]),
                    log_change_se=se[j],
                    unseen_input_mass=missing[j],
                    seen_factor=seen_gain[j],
                    unseen_factor=unseen_gain[j],
                    gradient_cosine=row["cosine"][j] if j < 2 else None,
                    ess=row["ess"][j] if j < 2 else None,
                    rate_variance_gain=row["prior_rv"][j] / row["proposal_rv"][j]
                    if j < 2
                    else None,
                )
                rows.append(r)
                print(
                    name,
                    hit,
                    f"{b[j]:.5g} -> {a[j]:.5g} x{a[j]/b[j]:.4f} log SE {se[j]:.3g} unseen {missing[j]:.2%}",
                )
    with (dest / "rates.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
