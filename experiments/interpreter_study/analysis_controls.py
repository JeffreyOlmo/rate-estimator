"""Teacher-cluster, capacity and PosteriorBench summaries for the study."""

import numpy as np
import pandas as pd

from .analysis import ROOT, completed, as_array, table, LOG10, LOG2, errors, confidence


def change_summary(a, b):
    """Uniform weighting over the fixed finite query set."""
    x, y = np.ravel(a) / LOG10, np.ravel(b) / LOG10
    t = x * x
    large = np.abs(x) >= 1
    tau = x >= 3
    negative = x <= -3

    def rate(z):
        return z.mean() if z.size else None

    return dict(
        rms=np.mean((x - y) ** 2) ** 0.5,
        change_mae=np.abs(x - y).mean(),
        null_rms=t.mean() ** 0.5,
        ratio=(np.mean((x - y) ** 2) / t.mean()) ** 0.5 if t.mean() > 1.0e-18 else None,
        slope=(x * y).sum() / t.sum() if t.sum() > 1.0e-14 else None,
        n10=int(large.sum()),
        right_sign=rate((x[large] * y[large]) > 0),
        n1000=int(tau.sum()),
        decrease1000=int(negative.sum()),
        median_true=np.median(x[tau]) if tau.any() else None,
        median_estimate=np.median(y[tau]) if tau.any() else None,
        correctly_large=rate(y[tau] >= 3),
        factor2_on_gain=rate(np.abs((y - x)[tau]) <= np.log10(2)),
        change_2x=rate(np.abs(x - y) < np.log10(2)),
    )


def native_edits():
    from .analysis import LAWS

    jobs = list(completed(["edits"]))
    reference = next(
        (f for f, _, _ in jobs if (f / "metrics-ground.npz").is_file()), None
    )
    if reference is None:
        return
    ground = as_array(reference / "metrics-ground.npz")
    records = []
    law_records = []

    def analyze(name, arr, labels, first=False):
        target = ground["first_truth" if first else "truth"][:, : arr.shape[1]]
        horizon = 1 if first else 8
        old = target[:, :, 0]
        pre = arr[:, :, 0]
        for j, edit in enumerate(labels, 1):
            real = target[:, :, j]
            true_change = real - old
            post = arr[:, :, j]
            delta = post - pre
            large = true_change >= 3 * LOG10
            centered_error = (delta - delta.mean(1, keepdims=True)) - (
                true_change - true_change.mean(1, keepdims=True)
            )
            target_centered = true_change - true_change.mean(1, keepdims=True)

            def summary(x, y, u, v, sel):
                bias = (u - v) / LOG10
                return {
                    **change_summary(x, y),
                    "n": x.size,
                    "post_mae": np.abs(bias).mean(),
                    "post_2x": (np.abs(u - v) <= LOG2).mean(),
                    "large_post_2x": (np.abs(u[sel] - v[sel]) <= LOG2).mean()
                    if sel.any()
                    else None,
                    "large_post_mae": np.abs(bias[sel]).mean() if sel.any() else None,
                }

            records.append(
                dict(
                    run=name,
                    horizon=horizon,
                    edit=edit,
                    pre_mae=np.abs((pre - old) / LOG10).mean(),
                    centered_ratio=np.linalg.norm(centered_error)
                    / np.linalg.norm(target_centered),
                    permuted_rms=np.mean(
                        ((np.roll(delta, 1, axis=1) - true_change) / LOG10) ** 2
                    )
                    ** 0.5,
                    true_mean=np.mean(real) / LOG10,
                    **summary(true_change, delta, post, real, large),
                )
            )
            for i, law in enumerate(LAWS):
                law_records.append(
                    dict(
                        run=name,
                        horizon=horizon,
                        edit=edit,
                        law=law,
                        **summary(true_change[i], delta[i], post[i], real[i], large[i]),
                    )
                )

    labels = jobs[0][2]["edits"]
    for first, prefix in ((False, ""), (True, "first_")):
        if prefix + "truth" not in ground:
            continue
        analyze("perfect-marginal-formula", ground[prefix + "oracle"], labels, first)
        analyze(
            "zero-with-true-base",
            np.repeat(ground[prefix + "truth"][:, :, :1], 4, axis=2),
            labels,
            first,
        )
        for control in ("unigram", "small_prior"):
            if prefix + control in ground:
                analyze(control, ground[prefix + control], labels, first)
    for folder, _, output in jobs:
        for name, item in output["models"].items():
            arr = as_array(folder / f"metrics-{name}.npz", item["result_sha"])
            np.testing.assert_array_equal(arr.pop("ids"), ground["ids"])
            for method, pred in arr.items():
                first = "first_" in method
                method = method.replace("first_", "")
                analyze(name + "/" + method, pred, labels, first)
                if method in ("basis", "formula") and pred.shape[1] > 16:
                    analyze(
                        name + "/" + method + "-subset", pred[:, :16], labels, first
                    )
    table("gelu_edits", records)
    table("edits_by_law", law_records)


def controlled():
    rows = []
    shifts = []
    clusters = []
    joint = []
    aligned = []
    for folder, spec, result in completed(["meta_eval"]):
        ref = as_array(folder / "metrics-ground.npz")
        labels = ref["case"]
        assert labels[0] == "base"
        ids = ref["subject"]
        true = ref["truth"]
        for key, record in result.items():
            for axis, metrics in record.get("alignment", {}).items():
                aligned.append(
                    dict(
                        run=key,
                        axis=axis,
                        step=record["step"],
                        **{
                            k: metrics[k]
                            for k in ("size", "recovered", "mean", "minimum")
                        },
                    )
                )
            arr = as_array(folder / f"metrics-{key}.npz", record["result_sha"])
            cfg = record["cfg"]
            count = min(64, cfg["subjects"])
            groups = {
                "seen": ids < count,
                "same_rule": (ids >= 80) & (ids < 80 + min(count, 16)),
                "novel": ids >= 96,
            }
            if count < 64:
                groups["unseen_small"] = (ids >= count) & (ids < 64)
            for output in ("pred", "trace", "recursive", "hard", "uniform"):
                if output not in arr:
                    continue
                q = arr[output]
                if np.abs(np.exp(q).sum(2) - 1.0).max() > 2.0e-6:
                    raise ArithmeticError(key)
                estimate = key if output == "pred" else key + "/" + output
                kl = (np.exp(true) * (true - q)).sum(2) / 4
                for name, mask in groups.items():
                    for i, case in enumerate(labels):
                        t = true[i, mask]
                        g = q[i, mask]
                        desc = dict(run=estimate, group=name, case=case)
                        rare = t < -8 * LOG10
                        info = {}
                        if output == "pred" and "trans" in arr:
                            a = ref["trans"][i, mask]
                            b = arr["trans"][i, mask]
                            loc = (np.exp(a) * (a - b)).sum(-1)
                            info.update(
                                local=loc.mean(),
                                observed=loc[:, :15].mean(),
                                dormant=loc[:, 15].mean(),
                            )
                        rows.append(
                            dict(
                                **desc,
                                subjects=int(mask.sum()),
                                kl=kl[i, mask].mean(),
                                entropy=-(np.exp(t) * t).sum(1).mean() / 4,
                                rare=int(rare.sum()),
                                rare_mae=np.abs(g[rare] - t[rare]).mean() / LOG10
                                if rare.any()
                                else None,
                                rare_2x=(np.abs(g[rare] - t[rare]) <= LOG2).mean()
                                if rare.any()
                                else None,
                                **info,
                                **errors(g - t),
                            )
                        )
                        if i:
                            x = t - true[0, mask]
                            y = g - q[0, mask]
                            large = x >= 3 * LOG10
                            values = dict(gain_subjects=large.any(1).sum())
                            if large.any():
                                old = (
                                    np.abs((true[0, mask] - q[0, mask])[large]) <= LOG2
                                )
                                post = np.abs((t - g)[large]) <= LOG2
                                ok = np.abs((x - y)[large]) <= LOG2
                                values.update(
                                    before2_on_gain=old.mean(),
                                    after2_on_gain=post.mean(),
                                    all_three=(old & post & ok).mean(),
                                )
                            shifts.append(
                                dict(**desc, **values, **change_summary(x, y))
                            )
                        if case in (
                            "base",
                            "up",
                            "down",
                            "large",
                            "row",
                            "readout",
                            "newlaw",
                            "step4096",
                            "step6144",
                            "dormant",
                            "rename",
                        ):
                            for sid, a, b, score in zip(
                                ids[mask], t, g, kl[i, mask], strict=True
                            ):
                                j = int(np.where(ids == sid)[0][0])
                                diff = (a - true[0, j]) / LOG10
                                pred = (b - q[0, j]) / LOG10
                                clusters.append(
                                    dict(
                                        **desc,
                                        sid=int(sid),
                                        kl=score,
                                        mae_decades=np.abs(a - b).mean() / LOG10,
                                        ms_change=((diff - pred) ** 2).mean(),
                                        ms_null=(diff**2).mean(),
                                    )
                                )
                        if record["options"]["name"] == "online" and (
                            (record["step"] == 2048 and case == "base")
                            or case == f'step{record["step"]}'
                        ):
                            joint.append(
                                dict(
                                    **desc,
                                    step=record["step"],
                                    kl=kl[i, mask].mean(),
                                    subjects=mask.sum(),
                                    rare=rare.sum(),
                                    rare2=(np.abs(g[rare] - t[rare]) <= LOG2).mean()
                                    if rare.any()
                                    else None,
                                    **errors(g - t),
                                )
                            )
    table("subject_scores", rows)
    table("subject_changes", shifts)
    table("subject_by_id", clusters)
    table("online_matched", joint)
    table("alignment", aligned)


def transfer_width():
    rows = []
    for folder, _, report in completed(["widths"]):
        for w, entry in report.items():
            values = as_array(folder / f"metrics-width-{w}.npz", entry["sha"])
            truth = values.pop("truth")
            for name, lp in values.items():
                for i, case in enumerate(entry["cases"]):
                    t = truth[i]
                    q = lp[i]
                    excess = (np.exp(t) * (t - q)).sum(1) / 4
                    extra = {}
                    if case not in ("base", "rename"):
                        extra = change_summary(t - truth[0], q - lp[0])
                    rows.append(
                        dict(
                            run=name,
                            width=int(w),
                            parameters=entry["parameters"],
                            subjects=entry["subjects"],
                            source_kl=entry["source_kl"],
                            case=case,
                            kl=excess.mean(),
                            **errors(q - t),
                            **extra,
                        )
                    )
    table("width_transfer", rows)


def finite():
    capacities = []
    rare = []
    for folder, spec, result in completed(["finite_eval"]):
        for key, r in result.items():
            cfg = r["config"]
            if cfg["task"] == "rare":
                for j, truth in enumerate(r["truth"]):
                    for estimator in ("direct", "explicit", "marginal"):
                        est = r[estimator][j]
                        rare.append(
                            dict(
                                run=key,
                                kind=estimator,
                                mechanism=r["source"],
                                mode=cfg["mode"],
                                seed=cfg["seed"],
                                denom=cfg["denom"],
                                step=r["step"],
                                horizon=j + 1,
                                count=r["counts"][j],
                                rejected=r["rejected"],
                                target=np.exp(truth),
                                prediction=np.exp(est),
                                bias=(est - truth) / LOG10,
                                error=abs(est - truth) / LOG10,
                            )
                        )
            else:
                a = as_array(folder / f"metrics-{key}.npz")
                rows = {
                    k: cfg[k]
                    for k in ("task", "size", "depth", "width", "map_seed", "seed")
                }
                for part in (
                    "train",
                    "test",
                    "reverse_train",
                    "reverse_test",
                    "correlation",
                    "affine_control",
                ):
                    rows.update({part + "_" + k: v for k, v in r[part].items()})
                for part, s in [("seen", slice(0, 96)), ("new", slice(96, None))]:
                    for lab, est, ref in [
                        ("uniform", "uniform", "uniform_truth"),
                        ("shift", "pred", "truth"),
                    ]:
                        d = (a[est][s] - a[ref][s]) / LOG10
                        rows[part + "_" + lab + "_mae"] = np.abs(d).mean()
                capacities.append(dict(run=key, step=r["step"], **rows))
    table("capacity", capacities)
    table("mechanisms", rare)


def empirical_reference(train_n):
    import json
    from .common import readpt, save_json, sha
    from .analysis import DATA
    from .behaviors import SOURCE, BANK, BEHAVIORS

    path = ROOT / "artifacts/posteriorbench-width64/rates.csv"
    saved = DATA / f"disjoint-behavior-reference-{train_n}.json"
    if saved.is_file():
        record = json.loads(saved.read_text())
        if path.is_file() and sha(path) != record["published_sha"]:
            raise ValueError("Published reference changed")
        assert len(record["target"]) == 140
        return record["target"]
    raw = pd.read_csv(path)
    verified = json.loads((DATA / "behavior_validation.json").read_text())
    assert verified["rules"] == list(BEHAVIORS)
    published = dict(zip(raw.task, raw.published))
    selected = dict(zip(raw.task, raw.designated))
    assert len(published) == 140
    target = {}
    # Source columns are alphabetical. This is checked independently using the labeler.
    ix = [sorted(BEHAVIORS).index(k) for k in BEHAVIORS]
    for file in sorted((SOURCE / BANK).glob("wc_*.pt")):
        obj = readpt(file)
        hits = obj["labels"][:, ix].long().numpy()
        assert len(hits) == len(set(obj["row_ids"])) == 4096
        assert verified["records"][file.stem]["rejected"] == 0
        assert hits.sum(0).tolist() == verified["records"][file.stem]["counts"]
        for i, evt in enumerate(BEHAVIORS):
            key = file.stem + "/" + evt
            total = round(published[key] * 50000000)
            assert abs(published[key] * 50000000 - total) < 1e-5
            n = 50000000 - len(hits)
            k = int(total - hits[:, i].sum())
            assert k > 0 and k <= n
            target[key] = dict(
                reference=k / n,
                reference_n=n,
                reference_k=k,
                scored=total >= 500,
                designated=bool(selected[key]),
                train_n=train_n,
                train_hits=int(hits[:train_n, i].sum()),
            )
    assert len(target) == 140 and sum(x["scored"] for x in target.values()) == 108
    save_json(saved, dict(published_sha=sha(path), train_n=train_n, target=target))
    return target


def behavior():
    jobs = [x for x in completed(["qscore"]) if x[1]["config"].get("prompts", 20) == 20]
    if not jobs:
        return
    from .behaviors import BEHAVIORS
    from scipy.stats import binom
    from .comparisons import interval

    rows = []
    dev = []
    hazards = []
    covered = set()
    refs = {}
    for folder, spec, result in jobs:
        prep = json_from_request(spec["config"]["data"])
        if prep["train"] not in refs:
            refs[prep["train"]] = empirical_reference(prep["train"])
        ref = refs[prep["train"]]
        for key, r in result.items():
            if list(BEHAVIORS) != r["behaviors"]:
                raise ValueError("Changed classifier order")
            for entry in r["estimates"]:
                prompt = entry["prompt"]
                dev.append(
                    dict(
                        run=key,
                        **{
                            k: v
                            for k, v in entry.items()
                            if k not in ("hits", "hazards")
                        },
                    )
                )
                for label, z in entry.get("hazards", {}).items():
                    hits = entry["hits"][BEHAVIORS.index(label)]
                    assert z["matched"] + z["residual"] == hits
                    target = ref[prompt + "/" + label]
                    n = entry["draws"]
                    lo, hi = confidence(z["residual"], n)
                    hazards.append(
                        dict(
                            run=key,
                            prompt=prompt,
                            event=label,
                            n=n,
                            **target,
                            **z,
                            hits=hits,
                            raw=hits / n,
                            lo_residual=lo,
                            hi_residual=hi,
                            within2=0.5 * target["reference"]
                            <= z["rate"]
                            <= 2 * target["reference"],
                        )
                    )
                for j, evt in enumerate(BEHAVIORS):
                    task = prompt + "/" + evt
                    rr = ref[task]
                    source = [(key, entry["hits"][j], entry["draws"])]
                    if task not in covered:
                        source.append(
                            ("in_domain_count", rr["train_hits"], rr["train_n"])
                        )
                        covered.add(task)
                    for method, k, n in source:
                        small, big = confidence(k, n)
                        p = rr["reference"]
                        raw = k / n
                        smooth = (k + 0.5) / (n + 1)
                        oracle = binom.cdf(np.floor(2 * n * p), n, p) - binom.cdf(
                            np.ceil(n * p / 2) - 1, n, p
                        )
                        low_ref, high_ref = confidence(
                            rr["reference_k"], rr["reference_n"]
                        )
                        rows.append(
                            dict(
                                run=method,
                                prompt=prompt,
                                event=evt,
                                task=task,
                                **rr,
                                hits=k,
                                draws=n,
                                observed=raw,
                                low=small,
                                high=big,
                                low_reference=low_ref,
                                high_reference=high_ref,
                                expected_hits=n * p,
                                oracle_zero=(1 - p) ** n,
                                oracle_within2=oracle,
                                in_interval=small <= p <= big,
                                within2=0.5 * p <= raw <= 2 * p,
                                smoothed=smooth,
                                smoothed_mae=abs(np.log10(smooth / p)),
                                smoothed_bias=np.log10(smooth / p),
                                absolute=abs(raw - p),
                            )
                        )
    table("behavior_by_prompt", dev)
    table("behavior_rates", rows)
    table("behavior_conditional", hazards)
    data = pd.DataFrame(rows)
    assert not data.duplicated(["task", "run"]).any()
    overall = []
    for key, df in data.groupby("run"):
        for name, sub in [
            ("scored", df[df.scored]),
            ("designated", df[df.designated]),
            ("all", df),
            ("rare", df[df.scored & (df.reference < 0.0001)]),
            ("common", df[df.reference >= 0.001]),
            ("resolved", df[df.scored & (df.expected_hits >= 16)]),
        ]:
            if not len(sub):
                continue
            overall.append(
                dict(
                    run=key,
                    subset=name,
                    n=len(sub),
                    zero=int((sub.hits == 0).sum()),
                    expected_zero=sub.oracle_zero.sum(),
                    expected_coverage2=sub.oracle_within2.mean(),
                    interval=sub.in_interval.mean(),
                    coverage2=sub.within2.mean(),
                    avg_absolute=sub.absolute.mean(),
                    smoothed_mae=sub.smoothed_mae.mean(),
                    smoothed_bias=sub.smoothed_bias.mean(),
                )
            )
    table("behavior", overall)
    endpoints = pd.DataFrame(dev)
    if not len(endpoints):
        return
    contrasts = []
    panels = {
        "response_nll": endpoints.pivot(index="prompt", columns="run", values="nll"),
        **{
            k: data[data.scored].groupby(["prompt", "run"])[k].mean().unstack("run")
            for k in ("absolute", "within2", "smoothed_mae")
        },
    }
    for metric, frame in panels.items():
        for method in frame.columns:
            refs = ["q-on-1"]
            if "-long-" in method:
                refs = ["q-on-long-1", method.replace("-long-", "-")]
            for base in refs:
                if method == base or base not in frame.columns:
                    continue
                diff = (frame[method] - frame[base]).dropna()
                contrasts.append(
                    dict(left=method, right=base, metric=metric, **interval(diff))
                )
    table("paired_prompt_effects", contrasts)


def json_from_request(key):
    import json
    from .analysis import DATA

    return json.loads((DATA / key / "request.json").read_text())["config"]
