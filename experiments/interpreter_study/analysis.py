"""Summarize completed study jobs on the local machine. Never choose weights from test scores."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from .forecast import lock

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "artifacts/interpreter_study"
TABLES = DATA / "tables"
LAWS = ["hex", "camel", "indent", "ifelse", "caps", "english", "spanish", "icl"]
LOG10 = math.log(10)
LOG2 = math.log(2)


def completed(stages=None):
    for f in sorted(DATA.glob("*/request.json")):
        spec = json.loads(f.read_text())
        if stages and spec["stage"] not in stages:
            continue
        result = f.parent / "summary.json"
        if result.is_file():
            yield f.parent, spec, json.loads(result.read_text())


def as_array(path, expected=None):
    if expected:
        with path.open("rb") as f:
            observed = hashlib.file_digest(f, "sha256").hexdigest()
        if observed != expected:
            raise ValueError(f"Changed array file {path}")
    with np.load(path, allow_pickle=False) as values:
        return dict(values)


def table(name, rows):
    if not len(rows):
        return
    TABLES.mkdir(exist_ok=True, parents=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    target = TABLES / (name + ".csv")
    tmp = target.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False, float_format="%.12g")
    tmp.replace(target)


def fits():
    records = []
    curves = []
    forecasts = []
    for path, spec, summary in completed(["gelu", "meta", "qtrain", "finite"]):
        collection = summary if "arms" in spec["config"] else {path.name: summary}
        for key, result in collection.items():
            cfg = result["config"]
            common = dict(run=key, batch_name=path.name, stage=spec["stage"])
            hist = result["history"]
            last = hist[-1]
            elapsed = prev = 0
            saved = {}
            for row in hist:
                if row["seconds"] < prev:
                    elapsed += prev
                prev = row["seconds"]
                out = {k: v for k, v in row.items() if isinstance(v, (int, float))}
                if "train_by_role" in row:
                    out["train"] = np.mean(row["train_by_role"])
                    out["isolated"] = row["train_by_role"][-1]
                if "seen" in row:
                    out.update(seen_nll=row["seen"]["nll"], dev_nll=row["dev"]["nll"])
                out["wall"] = elapsed + prev
                saved[row["step"]] = out
                curves.append(dict(**common, **out))
            info = {
                k: cfg[k]
                for k in (
                    "seed",
                    "batch",
                    "mode",
                    "access",
                    "width",
                    "depth",
                    "subjects",
                    "order",
                    "context",
                    "head",
                    "soft",
                    "known_x",
                    "first_only",
                    "rolling",
                    "extra",
                    "size",
                    "fraction",
                    "frac",
                    "roll",
                    "map_seed",
                    "resume",
                    "size",
                    "denom",
                    "task",
                    "source",
                    "dormant",
                    "pair",
                    "penalty",
                    "across_time",
                    "symmetry",
                    "edit_sd",
                    "posted",
                )
                if k in cfg
            }
            records.append(
                dict(
                    **common,
                    **info,
                    device_seconds=elapsed + prev,
                    trained=last["step"],
                    best_step=result.get("best_step", last["step"]),
                    criterion="kl"
                    if spec["stage"] == "meta"
                    else "fixed"
                    if spec["stage"] == "finite"
                    else "nll",
                    best=result.get("best", last.get("dev", {}).get("nll")),
                    last=last.get(
                        "kl", last.get("nll", last.get("dev", {}).get("nll"))
                    ),
                    selected_nll=saved[result.get("best_step", last["step"])].get(
                        "nll", last.get("dev", {}).get("nll")
                    ),
                    examples=cfg["batch"] * last["step"],
                    targets=sum(row.get("positions", 0) for row in hist) or None,
                    stop=result.get("stop", "fixed"),
                    parameters=result.get("parameters", result.get("params")),
                )
            )
            if "nll" not in last:
                continue
            for origin in (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288):
                if (
                    origin not in saved
                    or len([r for r in hist if 512 <= r["step"] <= origin]) < 4
                ):
                    continue
                # Meta validation has a known exact entropy, frozen across development checks.
                curve = lock(hist, origin, floor=last.get("entropy", 0))
                for name, vals in curve["forecast"].items():
                    step = int(name)
                    y = saved.get(step, {}).get("nll")
                    errors = {
                        method + "_error": pred - y if y is not None else None
                        for method, pred in vals.items()
                    }
                    forecasts.append(
                        dict(
                            **common,
                            origin=origin,
                            horizon=step,
                            curve_scale=curve["scale"],
                            actual=y,
                            exponent=curve["exponent"],
                            floor=curve["floor"],
                            origin_loss=saved[origin]["nll"],
                            fit_rmse=curve["training_rmse"],
                            **vals,
                            **errors,
                        )
                    )
    table("fits", records)
    table("curves", curves)
    table("forecasts", forecasts)


def errors(d):
    """All input differences are in natural logarithms."""
    x = np.ravel(d).astype(np.float64)
    u = np.abs(x)
    if not len(u):
        return dict(n=0)
    return dict(
        n=len(u),
        signed_decades=x.mean() / LOG10,
        mae_decades=u.mean() / LOG10,
        median_decades=np.median(u) / LOG10,
        p90_decades=np.quantile(u, 0.9) / LOG10,
        coverage2=np.mean(u <= LOG2),
        coverage10=np.mean(u <= LOG10),
        under10=np.mean(x < -LOG10),
        over10=np.mean(x > LOG10),
    )


def paired(a, b, seed=4849, samples=10000):
    """Paired differences. The first axis is a cluster, e.g. a law or a teacher."""
    delta = np.asarray(a) - np.asarray(b)
    if delta.ndim > 1:
        delta = delta.mean(axis=tuple(range(1, delta.ndim)))
    draws = (
        np.random.default_rng(seed)
        .choice(delta, (samples, len(delta)), replace=True)
        .mean(1)
    )
    return dict(
        clusters=len(delta),
        mean=float(delta.mean()),
        lo=float(np.quantile(draws, 0.025)),
        hi=float(np.quantile(draws, 0.975)),
        smaller=int((delta < 0).sum()),
    )


def confidence(h, n, alpha=0.05):
    # Two-sided Clopper-Pearson interval for the estimated sampler event rate.
    return (
        0.0 if h == 0 else float(beta.ppf(alpha / 2, h, n - h + 1)),
        1.0 if h == n else float(beta.ppf(1 - alpha / 2, h + 1, n - h)),
    )


def query_panel(name, lp, ref, records, by_law, index=None):
    select = np.arange(ref["truth"].shape[0])[:, None]
    if index is None:
        expected, kind, count = ref["truth"], ref["kind"], ref["seen"]
    else:
        expected, kind, count = (
            ref[k][select, index] for k in ("truth", "kind", "seen")
        )
    assert lp.shape == expected.shape
    delta = lp - expected
    for i, s in enumerate(("natural", "scrambled", "uniform")):
        use = kind == i
        for j in range(expected.shape[2]):
            d = delta[:, :, j]
            t = expected[:, :, j]
            occurrences = count[:, :, j]
            bands = dict(
                all=use,
                absent=use & (occurrences == 0),
                rare=use & (t < -8 * LOG10),
                extreme=use & (t < -20 * LOG10),
                seen=use & (occurrences > 0),
            )
            for bucket, rows in bands.items():
                if not rows.any():
                    continue
                group = dict(run=name, kind=s, horizon=j + 1, bucket=bucket)
                records.append(
                    dict(
                        **group,
                        **errors(d[rows]),
                        avg_log10=t[rows].mean() / LOG10,
                        paired_excess=-d[rows].mean() / (j + 1)
                        if i == 0 and bucket == "all"
                        else None,
                    )
                )
                if bucket == "all" or (j == 7 and bucket in ("absent", "rare")):
                    for law, a, b in zip(LAWS, d, rows, strict=True):
                        if not b.any():
                            continue
                        by_law.append(dict(**group, law=law, **errors(a[b])))


def first_rates(name, lp, reference, store, counts=None, any_output=None):
    tiny = 1.0e-300
    lg = np.log(np.maximum(reference, tiny))
    err = lp - lg
    assert np.max(np.abs(np.exp(lp.astype(float)).sum(1) - 1)) < 1.0e-5
    masks = {"positive": reference > 0}
    if counts is not None:
        masks.update(
            first_absent=(counts == 0),
            first_1=(counts == 1),
            first_2_9=(counts >= 2) & (counts < 10),
            first_10_plus=(counts >= 10),
        )
        if any_output is not None:
            unseen = any_output.sum(0) == 0
            masks["never_in_training_outputs"] = np.broadcast_to(unseen, counts.shape)
    for lo, hi in (
        (-np.inf, -10),
        (-10, -8),
        (-8, -7),
        (-7, -6),
        (-6, -5),
        (-5, -4),
        (-4, -3),
        (-3, 0),
    ):
        masks[f"[{lo},{hi})"] = (lg >= lo * LOG10) & (lg < hi * LOG10) & (reference > 0)
    for key, use in masks.items():
        if not use.any():
            continue
        mass = reference[use].sum()
        estimate = np.exp(lp[use].astype(float)).sum()
        contribution = (-err[use] * reference[use]).sum()
        shape = contribution / mass + np.log(estimate / mass)
        assert shape >= -1e-6
        store.append(
            dict(
                run=name,
                band=key,
                **errors(err[use]),
                mass=mass / len(LAWS),
                predicted=estimate / len(LAWS),
                mass_ratio=estimate / mass,
                normalized_kl=shape,
                kl=contribution / len(LAWS),
            )
        )


def variance_table(name, arr, ref, records):
    for key, horizons in [
        ("post", [1, 4, 8]),
        ("ar", [8]),
        ("joint_variance", [1, 4, 8]),
    ]:
        if key not in arr:
            continue
        vals = arr[key]
        joint = key == "joint_variance"
        indices = arr["local_idx" if joint else key + "_idx"]
        kind = ref["kind"][np.arange(len(LAWS))[:, None], indices]
        for pos, h in enumerate(horizons):
            for i, label in enumerate(["natural", "scrambled", "uniform"]):
                use = kind == i
                data = vals[:, :, pos][use]
                if not len(data):
                    continue
                plain = data[:, 0, 0]
                labels = (
                    ("uniform", "forward", "sqrt_forward", "prior_corrected", "blend")
                    if joint
                    else ("uniform", "raw", "prior_corrected", "sqrt_oracle", "tuned")
                )
                for a, proposal in enumerate(labels[: data.shape[1]]):
                    forced, ind = data[:, a, :2].T
                    cv = data[:, a, 2] if joint else None
                    records.append(
                        dict(
                            run=name,
                            mode=key,
                            kind=label,
                            horizon=h,
                            proposal=proposal,
                            mean_temperature=arr["temperatures"][:, pos].mean()
                            if proposal == "tuned"
                            else None,
                            n=len(plain),
                            mean_variance=forced.mean(),
                            mean_uniform=plain.mean(),
                            variance_ratio=forced.sum() / plain.sum(),
                            median_ratio=np.median(forced / np.maximum(plain, 1.0e-14)),
                            improved=(forced < plain).mean(),
                            median_ess=1 / np.median(1 + forced),
                            mean_sampled_ratio=ind.mean(),
                            median_sampled_ratio=np.median(ind),
                            control_ratio=cv.sum() / plain.sum() if joint else None,
                            control_median=np.median(cv / np.maximum(plain, 1.0e-14))
                            if joint
                            else None,
                            control_improved=(cv < plain).mean() if joint else None,
                        )
                    )


def exact():
    jobs = list(completed(["score"]))
    base = next(
        (
            path / "metrics-baseline.npz"
            for path, _, __ in jobs
            if (path / "metrics-baseline.npz").is_file()
        ),
        None,
    )
    if not base:
        return
    ref = as_array(base)
    records = []
    law_records = []
    summaries = []
    by_law = []
    variance = []
    first = []
    sequences = []
    assert (ref["kind"][:, :128] == 0).all()
    for name, k in [
        ("suffix_counts", "count"),
        ("independent_oracle", "oracle_independent"),
        ("alternate_oracle", "oracle_other"),
    ]:
        if k in ref:
            query_panel(name, ref[k], ref, records, law_records)
    for j, s in enumerate([1, 4, 16, 64, 128]):
        query_panel("mc-" + str(s), ref["mc"][:, :, j], ref, records, law_records)
    entropy = -ref["truth"][:, :128, -1] / ref["truth"].shape[-1]
    count = ref["count_nll"]
    for i, law in enumerate(LAWS):
        by_law.append(
            dict(
                run="suffix_counts",
                law=law,
                nll=count[i].mean(),
                entropy=entropy[i].mean(),
            )
        )
    for folder, spec, summary in jobs:
        if not spec["config"].get("reference"):
            continue
        for name, info in summary.items():
            arrays = as_array(folder / ("metrics-" + name + ".npz"), info["result_sha"])
            test = arrays["test_nll"]
            pred = arrays["pred"]
            kl1 = arrays["kl_first"]
            first_rates(
                name,
                arrays["first"],
                ref["first"],
                first,
                ref.get("first_occurrences"),
                ref.get("output_occurrences"),
            )
            query_panel(name, pred, ref, records, law_records)
            variance_table(name, arrays, ref, variance)
            extra = {}
            if "conditional_kl" in arrays:
                extra["integrated_kl"] = arrays["conditional_kl"].mean()
            if "swap" in arrays:
                extra.update(
                    swap_abs=np.abs(arrays["swap"]).mean(),
                    bayes_abs=np.abs(arrays["bayes"]).mean(),
                    xprior=arrays["x_prior"].mean(),
                    xpost=arrays["x_post"].mean(),
                    known=arrays["known"].mean(),
                )
            if "tape" in arrays:
                tape = arrays["tape"][arrays["tape_ok"]].mean((0, 1))
                extra.update(withheld=tape[0], correct=tape[1], swapped=tape[2])
            if "recursive" in arrays:
                ix = arrays["local_idx"]
                subset = pred[np.arange(len(LAWS))[:, None], ix]
                for label in ("direct_subset", "recursive", "traced"):
                    if label != "direct_subset" and label not in arrays:
                        continue
                    chosen = subset if label == "direct_subset" else arrays[label]
                    query_panel(
                        name + "/" + label, chosen, ref, records, law_records, index=ix
                    )
            excess = (ref["truth"][:, :128, -1] - pred[:, :128, -1]) / pred.shape[-1]
            summaries.append(
                dict(
                    run=name,
                    step=info["step"],
                    nll=test.mean(),
                    kl1=kl1.mean(),
                    paired_excess=excess.mean(),
                    **extra,
                )
            )
            for j in range(test.shape[-1]):
                sequences.append(
                    dict(
                        run=name,
                        horizon=j + 1,
                        nll=test[:, :, j].mean(),
                        cum_nll=test[:, :, : j + 1].mean(),
                        entropy=-ref["truth"][:, :128, j].mean() / (j + 1),
                        subject_nll=ref["subject_nll"][:, :, : j + 1].mean(),
                        integrated_kl=arrays["conditional_kl"][:, :, j].mean()
                        if "conditional_kl" in arrays
                        else None,
                    )
                )
            for j, law in enumerate(LAWS):
                by_law.append(
                    dict(
                        run=name,
                        law=law,
                        nll=test[j].mean(),
                        entropy=entropy[j].mean(),
                        paired_excess=excess[j].mean(),
                        kl1=kl1[j],
                        integrated_kl=arrays["conditional_kl"][j].mean()
                        if "conditional_kl" in arrays
                        else None,
                    )
                )
    table("exact", summaries)
    table("nll_by_law", by_law)
    table("exact_events", records)
    table("events_by_law", law_records)
    table("proposal_variance", variance)
    table("first_rates", first)
    table("nll_by_horizon", sequences)
    refrows = []
    for i, label in enumerate(("natural", "scrambled", "uniform")):
        mask = ref["kind"] == i
        for j in range(ref["truth"].shape[-1]):
            t = ref["truth"][:, :, j][mask]
            n = ref["seen"][:, :, j][mask]
            eff = ref["ess"][:, :, j][mask]
            refrows.append(
                dict(
                    kind=label,
                    horizon=j + 1,
                    n=len(n),
                    zero=(n == 0).sum(),
                    rare=(t < -8 * LOG10).sum(),
                    extreme=(t < -20 * LOG10).sum(),
                    median_ess=np.median(eff),
                    avg_log10=t.mean() / LOG10,
                    min_log10=t.min() / LOG10,
                    entropy=-t.mean() / (j + 1) if i == 0 else None,
                    count_nll=count[:, :, : j + 1].mean(),
                    subject_nll=ref["subject_nll"][:, :, : j + 1].mean(),
                )
            )
    table("reference_panel", refrows)


def greedy():
    jobs = [
        (p, s, r)
        for p, s, r in completed(["score"])
        if not s["config"].get("reference")
    ]
    if not jobs:
        return
    from .common import readpt

    ref = readpt(
        ROOT / "artifacts/prefix-prism/arc-greedy-reference/evaluation_reference.pt"
    )
    rows = []
    depth_rows = []
    archived = (
        ROOT
        / "artifacts/prefix-prism/prism-arc-eight-law-sequence-prefix-count-ce-64-100x-two-group-marker/validation.json"
    )
    last = json.loads(archived.read_text())[-1]
    for d, entry in last["depths"].items():
        depth_rows.append(
            dict(
                run="archived_gru",
                step=last["update"],
                horizon=int(d),
                n=entry["queries"],
                coverage2=entry["within2x"],
                nll128=entry["nll_per_token"],
            )
        )
    for folder, spec, result in jobs:
        for key, info in result.items():
            a = as_array(folder / f"metrics-{key}.npz", info["result_sha"])
            ys = a["greedy_outputs"]
            loss = a["test_nll"]
            assert ys.shape == loss.shape == (8, 1024, 32)
            for d in (1, 2, 4, 8, 16, 32):
                devs = []
                for i, tokens in enumerate(ys):
                    _, ix, counts = np.unique(
                        tokens[:, :d], axis=0, return_index=True, return_counts=True
                    )
                    keep = counts >= 10
                    devs.extend(
                        -loss[i, ix[keep], :d].sum(1)
                        - np.log(counts[keep] / len(tokens))
                    )
                assert len(devs) == last["depths"][str(d)]["queries"]
                depth_rows.append(
                    dict(
                        run=key,
                        step=info["step"],
                        horizon=d,
                        nll128=loss[:, :128, :d].mean(),
                        nll_all=loss[:, :, :d].mean(),
                        **errors(devs),
                    )
                )
            for i, law in enumerate(LAWS):
                probs = a["first"][i].astype(float)
                y = ref[law]["counts"].numpy()
                p = y / y.sum()
                eligible = np.zeros(len(y), dtype=bool)
                eligible[ref[law]["evaluation_ids"]] = True
                eligible &= y >= 5
                d = probs[:-1][eligible] - np.log(p[eligible])
                ok = y > 0
                kl = np.sum(p[ok] * (np.log(p[ok]) - probs[:-1][ok]))
                rows.append(
                    dict(
                        run=key,
                        law=law,
                        nll=a["test_nll"][i].mean(),
                        kl1=kl,
                        marker=np.exp(probs[-1]),
                        reference=a["marker_truth"][i],
                        **errors(d),
                    )
                )
    table("greedy", rows)
    table("greedy_depths", depth_rows)


def main():
    fits()
    exact()
    greedy()
    from .analysis_controls import (
        controlled,
        finite,
        behavior,
        native_edits,
        transfer_width,
    )
    from .accounting import resource_summary, exposures
    from .comparisons import main as contrasts
    from .longrun import profile
    from .novelty import summaries as novelty
    from .markov_tail import summaries as longer
    from .dependence import summaries as exchanges
    from .kl_bounds import limits
    from .inventory import summarize as inventory
    from .prompt_skill import compute as prompt_skill

    resource_summary()
    exposures()
    native_edits()
    controlled()
    transfer_width()
    finite()
    behavior()
    prompt_skill()
    contrasts()
    profile()
    novelty()
    longer()
    exchanges()
    limits()
    inventory()


if __name__ == "__main__":
    main()
