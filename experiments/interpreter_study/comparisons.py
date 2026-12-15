"""Preserve the paired sampling unit. No checkpoint selection or prediction fitting here."""

from functools import lru_cache
import numpy as np
import pandas as pd

from .analysis import TABLES, table, LOG2, LOG10, LAWS, completed, as_array


@lru_cache(maxsize=32)
def draws(n, sims=10000):
    ix = np.random.default_rng(4849).integers(n, size=(sims, n))
    # Identical cluster draws reused across all contrasts. Compress each draw
    # into multiplicities so many models can share one resampling matrix.
    return (
        np.bincount((ix + n * np.arange(sims)[:, None]).ravel(), minlength=n * sims)
        .reshape(sims, n)
        .astype(float)
    )


def interval(a, weight=None, comparison=None, *, sqrt=False):
    """Weighted cluster mean or ratio. Resample whole clusters with the same indices."""
    x = np.array(a, dtype=float)
    w = np.ones_like(x) if weight is None else np.asarray(weight, dtype=float)
    y = np.ones_like(x) if comparison is None else np.asarray(comparison, dtype=float)
    assert x.shape == y.shape == w.shape and x.ndim == 1
    assert np.isfinite(np.stack([x, y, w])).all() and (w > 0).all()
    num = x * w
    den = y * w
    assert den.sum() > 0 and den.min() >= 0
    ix = draws(len(x))
    estimate = num.sum() / den.sum()
    n = ix @ num
    d = ix @ den
    samples = n[d > 0] / d[d > 0]
    if sqrt:
        estimate = np.sqrt(estimate)
        samples = np.sqrt(samples)
    lo, hi = np.quantile(samples, (0.025, 0.975))
    return dict(n_clusters=len(x), value=estimate, lo=lo, hi=hi)


def digest(d, weight):
    """D has axes [optimization seed, law]. Each seed uses the same bank of examples."""
    d = np.asarray(d)
    by_seed = np.average(d, axis=1, weights=weight)
    by_law = d.mean(0)
    return dict(
        **interval(by_law, weight),
        lower_laws=(by_law < 0).sum(),
        seeds=len(d),
        min_seed=by_seed.min(),
        max_seed=by_seed.max(),
        **{"seed" + str(i + 1): z for i, z in enumerate(by_seed)},
    )


def comparisons():
    if not (TABLES / "nll_by_law.csv").is_file():
        return
    nll = pd.read_csv(TABLES / "nll_by_law.csv")
    events = pd.read_csv(TABLES / "events_by_law.csv")
    short = events[(events.kind == "natural") & (events.horizon == 8)]
    if not len(short):
        return
    all_runs = set(nll.run)
    rows = []
    rates = []
    for k, f in nll.groupby("run"):
        if k == "suffix_counts":
            continue
        f = f.set_index("law").loc[LAWS]
        for metric in ("nll", "kl1", "paired_excess", "integrated_kl"):
            if metric not in f or f[metric].isna().any():
                continue
            rates.append(dict(run=k, metric=metric, **interval(f[metric])))
        for key in ("all", "rare", "absent"):
            sel = short[(short.run == k) & (short.bucket == key)]
            if not len(sel):
                continue
            for metric in ("mae_decades", "coverage2", "signed_decades"):
                rates.append(
                    dict(
                        run=k,
                        metric=key + "_" + metric,
                        denominator=sel.n.sum(),
                        **interval(sel[metric], sel.n),
                    )
                )
    table("law_intervals", rates)

    contrasts = [
        # Repeated primary contrasts
        ("s-balanced-{}", "s-finger-{}"),
        ("s-balanced-{}", "s-none-{}"),
        ("s-balanced-{}", "s-scoring-{}"),
        ("s-balanced-{}", "s-random-{}"),
        ("s-random-{}", "s-random-finger-{}"),
        ("s-random-{}", "s-random-none-{}"),
        ("s-random-{}", "s-scoring-{}"),
        ("s-finger-{}", "s-none-{}"),
        ("c-on-{}", "c-pile-{}"),
        ("c-on-{}", "s-balanced-{}"),
        ("s-scoring-{}", "c-on-{}"),
        ("s-balanced-{}", "suffix_counts"),
        # Additional development-selected comparisons
        ("s-balanced-1", "s-shuffle-1"),
        ("s-random-long-1", "s-random-1"),
        ("s-scoring-long-1", "s-scoring-1"),
        ("s-balanced-long-1", "s-random-long-1"),
        ("s-balanced-long-1", "s-scoring-long-1"),
        ("s-balanced-1", "s-gap-1"),
        ("s-balanced-1", "s-mixed-1"),
        ("s-balanced-1", "s-equal-1"),
        ("s-balanced-1", "s-inverse-1"),
        ("s-balanced-long-1", "s-balanced-1"),
        ("c-on-long-1", "c-on-1"),
        ("c-on-1", "c-other-1"),
        ("c-on-1", "c-uniform-1"),
        ("c-on-1", "c-pile10-1"),
        ("c-on-1", "c-pile50-1"),
        ("c-roll3-1", "c-pile375-1"),
        ("c-roll4-1", "c-pile50-1"),
        ("p-on-1", "p-pile-1"),
        ("p-on-1", "p-other-1"),
        ("p-on-1", "p-uniform-1"),
        ("p-on-1", "c-on-1"),
        ("p-pile-1", "c-pile-1"),
        ("p-other-1", "c-other-1"),
        ("p-uniform-1", "c-uniform-1"),
        ("p-basis-1", "p-dense-1"),
        ("p-basis-1", "c-basis-1"),
        ("p-dense-1", "c-dense-1"),
        ("p-basis-1", "p-on-1"),
        ("p-basis-1", "p-basis-pile-1"),
        ("p-basis-extra-1", "p-basis-1"),
        ("s-n131072", "s-balanced-1"),
        ("s-w128", "s-balanced-1"),
        ("s-depth4", "s-balanced-1"),
    ]
    records = {name: part.set_index("law") for name, part in nll.groupby("run")}
    by_bucket = {
        key: part.set_index("law") for key, part in short.groupby(["run", "bucket"])
    }
    for a, b in contrasts:
        names = [
            (a.format(k), b.format(k))
            for k in range(1, 4 if "{}" in a else 2)
            if a.format(k) in all_runs and b.format(k) in all_runs
        ]
        if not names:
            continue
        for bucket, metrics in (
            ("loss", ("nll", "kl1", "paired_excess", "integrated_kl")),
            ("all", ("mae_decades", "coverage2", "signed_decades")),
            ("rare", ("mae_decades", "coverage2")),
            ("absent", ("mae_decades", "coverage2")),
        ):
            use = (
                records
                if bucket == "loss"
                else {k: v for (k, s), v in by_bucket.items() if s == bucket}
            )
            if any(x not in use for pair in names for x in pair):
                continue
            order = sorted(use[names[0][0]].index)
            weight = (
                np.ones(len(order))
                if bucket == "loss"
                else use[names[0][0]].loc[order, "n"].to_numpy()
            )
            for metric in metrics:
                diffs = []
                for left, right in names:
                    f, g = use[left], use[right]
                    assert sorted(f.index) == sorted(g.index) == order
                    if metric not in f or metric not in g:
                        continue
                    if bucket != "loss":
                        for df in (f, g):
                            np.testing.assert_array_equal(df.loc[order, "n"], weight)
                    delta = (f.loc[order, metric] - g.loc[order, metric]).to_numpy()
                    if np.isfinite(delta).all():
                        diffs.append(delta)
                if diffs:
                    assert len(diffs) == len(names)
                    rows.append(
                        dict(
                            left=a.replace("-{}", ""),
                            right=b.replace("-{}", ""),
                            metric=metric,
                            subset=bucket,
                            **digest(diffs, weight),
                        )
                    )
    table("paired_effects", rows)


def trajectory_accounting():
    """Use each original natural test path once. Conditional term errors telescope."""
    jobs = [j for j in completed(["score"]) if j[1]["config"].get("reference")]
    base = next(
        (
            p / "metrics-baseline.npz"
            for p, _, _ in jobs
            if (p / "metrics-baseline.npz").is_file()
        ),
        None,
    )
    if base is None:
        return
    ref = as_array(base)
    truth = ref["truth"][:, :128]
    assert all((ref["kind"][:, :128] == 0).flatten())
    rows = []
    first_miss = []
    for folder, _, result in jobs:
        for key, info in result.items():
            values = as_array(folder / f"metrics-{key}.npz", info["result_sha"])
            pred = values["pred"][:, :128]
            total = pred - truth
            inc = np.diff(total, axis=-1, prepend=np.zeros_like(total[:, :, :1]))
            np.testing.assert_allclose(inc.sum(-1), total[:, :, -1], atol=1e-10)
            # Error decomposition keeps cross-position covariances, even when errors cancel.
            levels = truth[:, :, -1] / LOG10
            for tag, keep in [
                ("all", np.ones_like(levels, dtype=bool)),
                ("rare", levels < -8),
                ("extreme", levels < -20),
                ("absent", ref["seen"][:, :128, -1] == 0),
            ]:
                if not keep.any():
                    continue
                incs = inc[keep]
                end = total[keep][:, -1]
                var = end.var()
                rows.append(
                    dict(
                        run=key,
                        step=info["step"],
                        subset=tag,
                        n=len(end),
                        bias=end.mean() / LOG10,
                        std=end.std() / LOG10,
                        factor_var=incs.var(0).sum() / LOG10**2,
                        covariance=(var - incs.var(0).sum()) / LOG10**2,
                        mae=np.abs(end).mean() / LOG10,
                        coverage2=(np.abs(end) <= LOG2).mean(),
                        every_factor2=(np.abs(incs) <= LOG2).all(1).mean(),
                        any_factor10=(np.abs(incs) > LOG10).any(1).mean(),
                        positive=(end > 0).mean(),
                    )
                )
            for j in range(8):
                u = inc[:, :, j].ravel() / LOG10
                true_factor = (
                    np.diff(truth, axis=-1, prepend=np.zeros_like(truth[:, :, :1]))[
                        :, :, j
                    ].ravel()
                    / LOG10
                )
                for label, mask in [
                    ("all", np.ones_like(u, dtype=bool)),
                    ("below1e-4", true_factor < -4),
                    ("above1e-2", true_factor >= -2),
                ]:
                    if not mask.any():
                        continue
                    first_miss.append(
                        dict(
                            run=key,
                            step=info["step"],
                            horizon=j + 1,
                            band=label,
                            n=int(mask.sum()),
                            true_avg=true_factor[mask].mean(),
                            bias=u[mask].mean(),
                            mae=np.abs(u[mask]).mean(),
                            rms=np.mean(u[mask] ** 2) ** 0.5,
                            within2=(np.abs(u[mask]) <= np.log10(2)).mean(),
                        )
                    )
    table("rate_decomposition", rows)
    table("factor_error", first_miss)


def controlled_intervals():
    path = TABLES / "subject_by_id.csv"
    if not path.is_file():
        return
    by = pd.read_csv(path)
    rows = []
    effects = []
    for (key, group, case), f in by.groupby(["run", "group", "case"]):
        assert not f.sid.duplicated().any()
        desc = dict(run=key, group=group, case=case)
        if case == "base":
            for metric in ("kl", "mae_decades"):
                rows.append(dict(**desc, metric=metric, **interval(f[metric])))
        elif f.ms_null.mean() > 1e-12:
            rows.append(
                dict(
                    **desc,
                    metric="rms_ratio",
                    **interval(f.ms_change, comparison=f.ms_null, sqrt=True),
                )
            )
    table("subject_intervals", rows)
    tests = [
        ("l-w-1", "l-no-1"),
        ("l-both-1", "l-w-1"),
        ("l-probe-1", "l-no-1"),
        ("l-logit-1", "l-probe-1"),
        ("l-edges-1", "l-w-1"),
        ("l-wired-1", "l-edges-1"),
        ("d-w-1", "d-no-1"),
        ("d-w-1", "d-w-ordered-1"),
        ("d-w-1", "d-w-fixed-1"),
        ("d-w-1/recursive", "d-w-1"),
        ("d-both-1/trace", "d-both-1/recursive"),
        ("l-w-1", "l-ordered-1"),
        ("l-w-1", "l-fixed-1"),
        ("l-n2048", "l-n64"),
        ("l-sym-1", "l-w-1"),
        ("l-dorm-edges-1", "l-dorm-w-1"),
        ("l-edits-1", "l-w-1"),
        ("l-2048-edges", "l-n2048"),
        ("over-time-w-delta", "over-time-w-none"),
        ("over-time-w-delta", "over-time-w-level"),
        ("over-time-w-none", "l-w-1"),
        ("replay-raw-shuf-last", "online-2048"),
        ("replay-both-shuf-last", "online-both-2048"),
    ]
    for (group, case), data in by.groupby(["group", "case"]):
        if group not in ("novel", "seen"):
            continue
        metric = "kl" if case in ("base", "rename") else "ms_change"
        frame = data.pivot(index="sid", columns="run", values=metric)
        for left, right in tests:
            if left not in frame or right not in frame:
                continue
            f = frame[[left, right]].dropna()
            if f.empty:
                continue
            effects.append(
                dict(
                    left=left,
                    right=right,
                    group=group,
                    case=case,
                    metric=metric,
                    **interval(f[left] - f[right]),
                )
            )
    table("paired_subject_effects", effects)


def conditional_reference():
    jobs = list(completed(["conditional"]))
    if not jobs:
        return
    folder, _, _ = jobs[0]
    ref = as_array(folder / "metrics-conditional.npz")
    rows = []
    laws = []
    for key, items in ref.items():
        assert items.shape == (8, 128, 8)
        for j in range(1, 9):
            vals = items[:, :, :j].mean(2)
            # Conditional sampling variability, holding the eight laws fixed.
            fixed_se = (vals.var(1, ddof=1).sum() / 128) ** 0.5 / len(vals)
            rows.append(
                dict(
                    field=key,
                    horizon=j,
                    fixed_se=fixed_se,
                    last=items[:, :, j - 1].mean(),
                    **interval(vals.mean(1)),
                )
            )
        for law, z in zip(LAWS, items, strict=True):
            laws.append(
                dict(
                    field=key,
                    law=law,
                    value=z.mean(),
                    se=z.mean(1).std(ddof=1) / len(z) ** 0.5,
                )
            )
    table("conditional_reference", rows)
    table("conditional_by_law", laws)


def main():
    comparisons()
    trajectory_accounting()
    controlled_intervals()
    conditional_reference()


if __name__ == "__main__":
    main()
