"""Occurrence diagnostics. Training labels are screened first. No fitting occurs here."""

import torch
import numpy as np


def grams(rows, n, vocab):
    # At n=4, vocab**4 remains smaller than 2**63 for this model.
    assert n >= 1 and vocab**n < 2**63
    width = rows.size(1) - n + 1
    z = rows[:, :width]
    for j in range(1, n):
        z = z * vocab + rows[:, j : j + width]
    return z


def lookup(train, query, n, vocab):
    ids = grams(train, n, vocab).flatten().sort().values
    q = grams(query, n, vocab).contiguous()
    return torch.searchsorted(ids, q, right=True) - torch.searchsorted(ids, q)


def measure(path, banks, refs, vocab):
    from .evaluation import output_arrays

    train = [b["train"][:, b["n"] :] for b in banks]
    all_train = torch.cat(train)
    queries = torch.cat([r["q"] for r in refs])
    global_counts = {
        n: lookup(all_train, queries, n, vocab).split(len(refs[0]["q"]))
        for n in (1, 2, 3, 4)
    }
    items = []
    for i, (y, r) in enumerate(zip(train, refs, strict=True)):
        q = r["q"]
        after = torch.stack(
            [
                torch.bincount(y[:, t], minlength=vocab)[q[:, t]]
                for t in range(q.size(1))
            ],
            1,
        )
        torch.testing.assert_close(after[:, 0], r["train_count"][:, 0])
        out = dict(by_position=after, query=q)
        for n in range(1, 5):
            out[f"law{n}"] = lookup(y, q, n, vocab)
            out[f"global{n}"] = global_counts[n][i]
            assert (out[f"law{n}"] <= out[f"global{n}"]).all()
        items.append(out)
    output_arrays(path, items)


def pair_probabilities(truth, kind, threshold):
    """Maximum number of pairs within a law, then minimum total log-rate distance."""
    from scipy.optimize import linear_sum_assignment

    out = []
    for i, (row, tag) in enumerate(zip(truth, kind, strict=True)):
        u, v = np.flatnonzero(tag == 0), np.flatnonzero(tag == 1)
        cost = np.abs(row[u, None] - row[None, v])
        penalty = 1 + min(cost.shape) * threshold
        a, b = linear_sum_assignment(np.where(cost <= threshold, cost, penalty))
        for j, k in zip(a, b, strict=True):
            if cost[j, k] <= threshold:
                out.append((i, u[j], v[k]))
    return np.array(out, dtype=int).reshape(-1, 3)


def summaries():
    from .analysis import completed, table, as_array, errors, LOG10, LAWS

    jobs = [
        (f, info)
        for f, spec, info in completed(["score"])
        if spec["config"].get("reference")
    ]
    if not jobs:
        return
    path = next(
        (
            folder / "metrics-novelty.npz"
            for folder, info in jobs
            if (folder / "metrics-novelty.npz").exists()
        ),
        None,
    )
    if path is None:
        return
    main = next(
        (
            folder / "metrics-baseline.npz"
            for folder, info in jobs
            if (folder / "metrics-baseline.npz").exists()
        ),
        None,
    )
    ref = as_array(main)
    counts = as_array(path)
    np.testing.assert_array_equal(counts["query"], ref["query"])
    descriptions = []
    results = []
    matched = []
    by_law = []
    rate = ref["truth"][:, :, -1] / LOG10
    matches = {
        delta: pair_probabilities(rate, ref["kind"], delta)
        for delta in (0.02, 0.1, 0.25, 0.5)
    }
    filters = {}
    for i, kind in enumerate(("natural", "scrambled", "uniform")):
        absent = (ref["seen"][:, :, -1] == 0) & (ref["kind"] == i)
        for key, arr in counts.items():
            if key == "query":
                continue
            known = (arr > 0).all(-1)
            for state, mask in (("all_known", known), ("novel_piece", ~known)):
                take = absent & mask
                if not take.any():
                    continue
                filters[(kind, key, state)] = take
                descriptions.append(
                    dict(
                        kind=kind,
                        component=key,
                        group=state,
                        n=take.sum(),
                        total=absent.sum(),
                        fraction=take.sum() / absent.sum(),
                        average_log10=ref["truth"][:, :, -1][take].mean() / LOG10,
                    )
                )

    def add(name, pred):
        final = pred[:, :, -1] - ref["truth"][:, :, -1]
        for threshold, pairs in matches.items():
            i, u, v = pairs.T
            target = rate[i, u] - rate[i, v]
            natural = final[i, u] / LOG10
            scrambled = final[i, v] / LOG10
            delta = natural - scrambled

            def row(ix):
                return dict(
                    run=name,
                    threshold=threshold,
                    n=int(ix.sum()),
                    true_gap=target[ix].mean(),
                    mean_abs_gap=np.abs(target[ix]).mean(),
                    natural=natural[ix].mean(),
                    scrambled=scrambled[ix].mean(),
                    difference=delta[ix].mean(),
                    median_difference=np.median(delta[ix]),
                    natural_lower=(delta[ix] < 0).mean(),
                )

            matched.append(row(i >= 0))
            for j in np.unique(i):
                by_law.append(dict(law=LAWS[j], **row(i == j)))
        for (kind, key, state), mask in filters.items():
            results.append(
                dict(
                    run=name,
                    kind=kind,
                    component=key,
                    group=state,
                    **errors(final[mask]),
                )
            )

    for f, info in jobs:
        for name, s in info.items():
            with np.load(
                f / ("metrics-" + name + ".npz"), allow_pickle=False
            ) as record:
                add(name, record["pred"])
    add("suffix_counts", ref["count"])
    add("independent_oracle", ref["oracle_independent"])
    table("component_exposure", descriptions)
    table("component_accuracy", results)
    table("matched_probability", matched)
    table("matched_by_law", by_law)
