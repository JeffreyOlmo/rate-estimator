"""Project the two continued confidence sets and compute their worst log errors."""

from pathlib import Path
import csv
import json
import math

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
path = (
    OUT.parents[1]
    / "artifacts/checkpoint_grid_qwen_pile4m_1216b_continued/event_rates.pt"
)
d = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
k = d["counts"].numpy()
with (OUT / "count_bounds.csv").open() as f:
    rows = list(csv.DictReader(f))
index = np.searchsorted([int(r["k"]) for r in rows], k)
assert np.array_equal(np.array([int(r["k"]) for r in rows])[index], k)
order = np.flatnonzero(k >= 1000)
order = order[np.argsort(-k[order])]
cases = [
    dict(tokens=" ".join(map(str, d["tokens"][int(i)].tolist())), count=int(k[i]))
    for i in order
]
summary = {}
for j, name in enumerate(d["arms"]):
    logq = d["log_rates"][:, j].numpy().astype(float)
    lo = np.array([float(r[f"continued_{name}_profile_log_lower"]) for r in rows])[
        index
    ]
    hi = np.log([float(r[f"continued_{name}_profile_upper"]) for r in rows])[index]
    err = np.maximum(logq - lo, hi - logq)
    minimax = (hi - lo) / 2
    summary[name] = dict(
        observed=len(k),
        within_two=int((err <= math.log(2)).sum()),
        best_error_bound_nats=float(err.min()),
        median_error_bound_nats=float(np.median(err)),
        median_common_bound_nats=float(np.median(err[order])),
        best_possible_minimax_bound_nats=float(minimax.min()),
    )
    np.save(OUT / (name + "_log_error_nats.npy"), err, allow_pickle=False)
    for case, i in zip(cases, order):
        case.update(
            {
                name + "_prediction": math.exp(logq[i]),
                name + "_log_lower": lo[i],
                name + "_log_upper": hi[i],
                name + "_error_bound_nats": err[i],
                name + "_log10_factor_bound": err[i] / math.log(10),
                name + "_minimax_nats": minimax[i],
            }
        )
with (OUT / "analytical.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cases[0]))
    w.writeheader()
    w.writerows(cases)
(OUT / "analytical.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary, cases[0], flush=True)
