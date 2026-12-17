"""Check the published rate intervals without the private trajectory archives."""

import csv
import json
import math

import numpy as np

from research.paired_likelihood_bounds import (
    OUT,
    finite_intervals,
    unrestricted_profile,
)


def panel():
    with (OUT / "common.csv").open() as f:
        return {tuple(map(int, r["tokens"].split())): r for r in csv.DictReader(f)}


def compare(ids):
    if len(ids) != 5 or any(not 0 <= i < 248320 for i in ids):
        raise ValueError("Supply five token IDs between 0 and 248319")
    row = panel().get(tuple(ids))
    if row is None:
        return {"in_common_panel": False}
    return dict(
        in_common_panel=True,
        count=int(row["count"]),
        denominator=10_000_000,
        observed=float(row["observed"]),
        archived_gpu_rates={
            arm: float(row["continued_" + arm]) for arm in ("greedy", "annealed")
        },
        simultaneous_interval=[float(row[k]) for k in ("lower", "upper")],
    )


def check():
    meta = json.loads((OUT / "summary.json").read_text())
    rows = list(panel().values())
    if len(rows) != meta["common"]:
        raise ValueError("Unexpected panel size")
    k = np.array([int(r["count"]) for r in rows])
    n, N, alpha = meta["n"], meta["N"], meta["alpha"]
    lower, upper = finite_intervals(k, N, n, alpha)
    for key, reference in (
        ("lower", lower / N),
        ("upper", upper / N),
        ("observed", k / n),
    ):
        np.testing.assert_array_equal([float(r[key]) for r in rows], reference)
    with (OUT / "analytical.csv").open() as f:
        cases = {r["tokens"]: r for r in csv.DictReader(f)}
    report = {}
    for arm in ("greedy", "annealed"):
        key = "continued_" + arm
        fit = meta["fits"][key]
        radius = (
            fit["max_log_likelihood"] - fit["log_likelihood"] - math.log(alpha)
        ) / n
        lo, hi = unrestricted_profile(k, n, radius)
        q = np.array([float(r[key]) for r in rows])
        worst = np.maximum(np.log(q) - lo, np.log(hi) - np.log(q))
        np.testing.assert_allclose(
            worst,
            [float(cases[r["tokens"]][arm + "_error_bound_nats"]) for r in rows],
            rtol=1e-10,
        )
        inside = (lower / N >= q / 2) & (upper / N <= q * 2)
        outside = (upper / N < q / 2) | (lower / N > q * 2)
        result = dict(
            within=int(inside.sum()),
            outside=int(outside.sum()),
            unresolved=int((~(inside | outside)).sum()),
        )
        if result != fit["common_finite_frame_2x"]:
            raise ValueError(f"Interval classification mismatch for {arm}")
        report[arm] = dict(
            finite_frame_2x=result,
            empirical_2x=int((abs(np.log(q * n / k)) <= math.log(2)).sum()),
            likelihood_2x=int((worst <= math.log(2)).sum()),
        )
    return dict(events=len(rows), draws=n, frame=N, **report)
