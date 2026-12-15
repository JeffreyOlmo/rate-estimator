"""Separate event-level prevalence from variation across prompts. See TRANSFER.md."""

import numpy as np
import pandas as pd

from .analysis import TABLES, table


def score(q, p, n, m):
    q, p, n, m = (np.asarray(t, float) for t in (q, p, n, m))
    if (n <= 1).any() or (m <= 1).any() or not (p > 0).all():
        raise ValueError("Missing response counts")
    pairs = (q[:, None] - p[None, :]) ** 2
    coverage = (p[None, :] * 0.5 <= q[:, None]) & (q[:, None] <= 2 * p[None, :])
    observed = np.diag(pairs).mean()
    shuffled = pairs.mean()
    cov = ((q - q.mean()) * (p - p.mean())).mean()
    assert np.isclose(shuffled - observed, 2 * cov, rtol=1e-10, atol=1e-15)
    noise = np.mean(q * (1 - q) / (n - 1) + p * (1 - p) / (m - 1))
    return dict(
        prompts=len(q),
        reference_mean=p.mean(),
        predicted_mean=q.mean(),
        mse=observed,
        sampling=noise,
        corrected=observed - noise,
        permuted=shuffled,
        reduction=shuffled - observed,
        hit=np.diag(coverage).mean(),
        random_hit=coverage.mean(),
        gain=np.diag(coverage).mean() - coverage.mean(),
    )


def compute():
    path = TABLES / "behavior_rates.csv"
    if not path.is_file():
        return
    x = pd.read_csv(path)
    result = []
    for dataset, frame in [("scored", x[x.scored]), ("all", x)]:
        for (run, event), group in frame.groupby(["run", "event"]):
            result.append(
                dict(
                    run=run,
                    subset=dataset,
                    event=event,
                    **score(
                        group.observed, group.reference, group.draws, group.reference_n
                    ),
                )
            )
    table("behavior_permutations", result)
    rows = []
    for (run, subset), f in pd.DataFrame(result).groupby(["run", "subset"]):

        def avg(k):
            return np.average(f[k], weights=f.prompts)

        rows.append(
            dict(
                run=run,
                subset=subset,
                events=len(f),
                n=f.prompts.sum(),
                mse=avg("mse"),
                corrected=avg("corrected"),
                permuted=avg("permuted"),
                hit=avg("hit"),
                random_hit=avg("random_hit"),
                gain=avg("gain"),
                positive=int((f.reduction > 0).sum()),
            )
        )
    table("behavior_specificity", rows)
