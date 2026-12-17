"""Likelihood sets and simultaneous finite-frame bounds for the paired Qwen fits.

From the repository root run python -m research.paired_likelihood_bounds
An optional --tokens ID ID ID ID ID looks up one case after the full audit.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts"
BANK = DATA / "checkpoint_grid_qwen_pile4m_1216b"
OUT = ROOT / "research" / "paired_likelihood_bounds"
ARMS = ("greedy", "annealed")


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def likelihood(k, logp, alpha, groups=1):
    n = int(k.sum())
    ll = float(np.sum(k * logp.astype(np.float64)))
    # Equal-sized time panels have a different conditional law at each time.
    mle = float(np.sum(k * np.log(k / (n / groups))))
    assert mle >= ll - 1e-6
    cut = ll + math.log(alpha)
    return dict(
        n=n,
        log_likelihood=ll,
        cutoff=cut,
        ce_per_token=-ll / (5 * n),
        max_log_likelihood=mle,
        kl_radius=(mle - cut) / n,
    )


def unrestricted_profile(count, n, radius):
    """Sharp unrestricted projection. Return lower endpoint in log space."""
    p = np.asarray(count, dtype=float) / n
    assert np.all((p >= 0) & (p < 1)) and radius > 0
    # Parameterize by the change t in log odds. KL = log(1-p+p exp(t)) - p*t.
    logp = np.log(np.where(p == 0, 1, p))
    logc = np.log1p(-p)

    def endpoint(sign):
        a = np.zeros_like(p)
        b = (
            (radius - logc) / np.where(p == 0, 1, p)
            if sign < 0
            else (radius - logp) / (1 - p)
        )
        for _ in range(65):
            t = sign * (a + b) / 2
            above = np.logaddexp(logc, logp + t) - p * t >= radius
            b = np.where(above, abs(t), b)
            a = np.where(above, a, abs(t))
        return logp + sign * b - np.logaddexp(logc, logp + sign * b)

    lo = np.where(p == 0, -np.inf, endpoint(-1))
    hi = np.where(p == 0, -np.expm1(-radius), np.exp(endpoint(1)))
    return lo, hi


def finite_intervals(count, N, n, alpha):
    """Invert equal-tail tests. There are at most N labels with positive mass."""
    count = np.asarray(count, np.int64)
    assert 0 < n < N and np.all((count >= 0) & (count <= n))
    tail = alpha / (2 * N)

    # K is the population multiplicity. Swap the margins to keep the small one last.
    def accepted(K, lower):
        if lower:
            return hypergeom.sf(count - 1, N, n, K) >= tail
        return hypergeom.cdf(count, N, n, K) >= tail

    # Start near the data so both tail calls run quickly. Verify the bracket.
    end = N - n + count
    start = np.minimum(
        end, np.ceil((count + 12 * np.sqrt(count + 1) + 100) * (N / n)).astype(np.int64)
    )
    if (
        not accepted(start, True).all()
        or (accepted(start, False) & (start < end)).any()
    ):
        start = end

    def search(lower):
        a, b = count - 1, start + 1
        while np.any(b - a > 1):
            i = (a + b) // 2
            right = accepted(np.maximum(i, 0), lower) == lower
            b = np.where(right & (b - a > 1), i, b)
            a = np.where(~right & (i > a), i, a)
        return b if lower else a

    L, U = search(True), search(False)
    assert (L >= count).all() and (L <= U).all() and (U <= end).all()
    assert accepted(L, True).all() and accepted(U, False).all()
    assert not (accepted(np.maximum(L - 1, 0), True) & (L > count)).any()
    assert not (accepted(np.minimum(U + 1, N), False) & (U < end)).any()
    return L, U


def write_rows(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def small(alpha):
    test = load(DATA / "checkpoint_grid_qwen_temp_fit_1216a" / "test.pt")
    assert torch.equal(test["greedy"]["keys"], test["annealed"]["keys"])
    assert torch.equal(test["greedy"]["counts"], test["annealed"]["counts"])
    result = {}
    for arm in ARMS:
        d = test[arm]
        times = d["keys"][:, 0].numpy()
        k = d["counts"].numpy()
        lp = d["log_rates"].numpy()
        result[arm] = {
            "pooled_descriptive_only": likelihood(k, lp, alpha, len(np.unique(times)))
        }
        for t in np.unique(times):
            sub = times == t
            assert k[sub].sum() == 1024
            result[arm][str(t)] = likelihood(k[sub], lp[sub], alpha)
    return result


def main(alpha, tokens):
    assert 0 < alpha < 1
    OUT.mkdir(exist_ok=True)
    meta = json.loads((BANK / "manifest.json").read_text())
    n, N = meta["eval_count"], meta["eligible"][2]
    records = [v for key, v in meta["outputs"].items() if key.startswith("eval_")]
    assert len(records) == 20 and sum(v["done"] for v in records) == n
    assert all(v["rejected"] == 0 for v in records)
    results = dict(
        alpha=alpha,
        n=n,
        N=N,
        gap=-math.log(alpha),
        small_repeated_panel=small(alpha),
        fits={},
    )
    fits = results["fits"]
    files = {}
    for run in ("continued", "fit"):
        folder = DATA / (BANK.name + "_" + run)
        metrics = json.loads((folder / "metrics.json").read_text())
        d = load(folder / "event_rates.pt")
        files[run] = d
        assert d["denominator"] == n and tuple(d["arms"]) == ARMS
        if run == "continued":
            k = d["counts"].numpy()
            y = d["tokens"].numpy()
            assert k.sum() == n and k.min() > 0 and len(k) == metrics["unique"]
            common = np.flatnonzero(k >= 1000)
            common = common[np.argsort(-k[common])]
            assert len(common) == 394
            results["distinct"] = len(k)
            results["common"] = len(common)
            results["min_compatible_ll_bound"] = float(np.sum(k * np.log(k / N)))
        else:
            assert np.array_equal(k, d["counts"].numpy()) and np.array_equal(
                y, d["tokens"].numpy()
            )
        for j, arm in enumerate(ARMS):
            name = run + "_" + arm
            lp = d["log_rates"][:, j].numpy()
            info = fits[name] = likelihood(k, lp, alpha)
            assert abs(info["ce_per_token"] - metrics[arm]["ce"]) < 1e-10
            assert (
                abs(
                    info["kl_radius"]
                    + math.log(alpha) / n
                    - metrics[arm]["final"]["kl"]
                )
                < 1e-10
            )
            info["step"] = metrics["best_step"][arm]
            info["all_compatible_frame_laws_pass"] = (
                results["min_compatible_ll_bound"] >= info["cutoff"]
            )
            info["never_seen_unrestricted_upper"] = -math.expm1(-info["kl_radius"])
            print(name, info, flush=True)
    for info in fits.values():
        info["included_snapshots"] = [
            a for a, r in fits.items() if r["log_likelihood"] >= info["cutoff"]
        ]
    # A difference between two admissible snapshots is a lower bound on set width.
    for name, info in fits.items():
        run, arm = name.split("_")
        lp = files[run]["log_rates"][:, ARMS.index(arm)].numpy().astype(float)
        diff = np.zeros(len(k))
        for other in info["included_snapshots"]:
            stage, label = other.split("_")
            pred = files[stage]["log_rates"][:, ARMS.index(label)].numpy()
            np.maximum(diff, np.abs(lp - pred), out=diff)
        info["snapshot_disagreement_over_2"] = int((diff > math.log(2)).sum())
        info["common_snapshot_disagreement_over_2"] = int(
            (diff[common] > math.log(2)).sum()
        )
    counts = np.union1d(np.array([0, 10, 100, 1000]), k)
    L, U = finite_intervals(counts, N, n, alpha)
    bounds = [
        dict(
            k=int(c),
            lower_count=int(lower),
            upper_count=int(u),
            lower=lower / N,
            upper=u / N,
        )
        for c, lower, u in zip(counts, L, U)
    ]
    for name, info in fits.items():
        lo, hi = unrestricted_profile(counts, n, info["kl_radius"])
        for row, lower, h in zip(bounds, lo, hi):
            row[name + "_profile_log_lower"] = lower
            row[name + "_profile_upper"] = h
    write_rows("count_bounds.csv", bounds)

    def case(i):
        j = np.searchsorted(counts, k[i])
        row = dict(
            tokens=" ".join(map(str, y[i])),
            count=int(k[i]),
            observed=k[i] / n,
            lower=L[j] / N,
            upper=U[j] / N,
        )
        for name in fits:
            run, arm = name.split("_")
            p = math.exp(float(files[run]["log_rates"][int(i), ARMS.index(arm)]))
            row[name] = p
            row[name + "_factor_bound"] = max(row["upper"] / p, p / row["lower"])
        return row

    rows = [case(i) for i in common]
    write_rows("common.csv", rows)
    for name, info in fits.items():
        q = np.array([r[name] for r in rows])
        low = np.array([r["lower"] for r in rows])
        high = np.array([r["upper"] for r in rows])
        inside = (low >= q / 2) & (high <= 2 * q)
        outside = (high < q / 2) | (low > 2 * q)
        info["common_finite_frame_2x"] = dict(
            within=int(inside.sum()),
            outside=int(outside.sum()),
            unresolved=int((~(inside | outside)).sum()),
        )
        print(name, info["common_finite_frame_2x"], flush=True)
    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    if tokens:
        ids = np.flatnonzero(np.all(y == tokens, axis=1))
        print(case(ids[0]) if len(ids) else dict(count=0, lower=0, upper=U[0] / N))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--tokens", type=int, nargs=5)
    args = parser.parse_args()
    main(args.alpha, args.tokens)
