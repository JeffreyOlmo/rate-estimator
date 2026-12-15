"""Longer Markov sequences evaluated from archived transition tables, with no refitting."""

import re

import numpy as np

from .analysis import LOG10, LOG2, as_array, completed, table


def pair(logp):
    # x=(a,b), a,b uniform. Sum P(y|a,b) P(z|b,y) over the hidden pair.
    n = logp.shape[0]
    transitions = np.exp(logp).reshape(n, 4, 4, 4)
    p0 = transitions.sum(1) / 16
    return (p0[..., None] * transitions).sum(1).reshape(n, 16)


def full(logp, length):
    if length < 2:
        raise ValueError("Need a complete pair")
    n = logp.shape[0]
    lp = np.log(pair(logp))
    for _ in range(2, length):
        lp = (lp.reshape(n, -1, 16, 1) + logp[:, None]).reshape(n, -1)
    np.testing.assert_allclose(np.exp(lp).sum(-1), 1, rtol=1e-8)
    return lp


def exact_kl(true, pred, length):
    """Exact marginal KL per symbol for each subject, without enumerating histories."""
    if length < 2:
        raise ValueError("Need a complete pair")
    occ = pair(true)
    num = (occ * (np.log(occ) - np.log(pair(pred)))).sum(-1)
    p = np.exp(true)
    loc = (p * (true - pred)).sum(-1)
    for _ in range(2, length):
        num += (occ * loc).sum(-1)
        occ = (occ[..., None] * p).reshape(-1, 4, 16).sum(1)
    return num / length


def draw(logp, length, count, seed):
    """Return the initial pair followed by successive symbols under the true law."""
    rng = np.random.default_rng(seed)
    n = logp.shape[0]
    idx = np.arange(n)[:, None]
    cdf = np.exp(logp).cumsum(-1)[..., :-1]

    def sample(z):
        return (rng.random((n, count, 1)) >= z).sum(-1)

    ctx = sample(pair(logp).cumsum(-1)[:, None, :-1])
    codes = [ctx]
    for _ in range(2, length):
        y = sample(cdf[idx, ctx])
        codes.append(y)
        ctx = (ctx % 4) * 4 + y
    return codes


def score(logp, codes, length):
    idx = np.arange(len(logp))[:, None]
    ctx = codes[0]
    lp = np.log(pair(logp))[idx, ctx]
    for y in codes[1 : length - 1]:
        lp += logp[idx, ctx, y]
        ctx = (ctx % 4) * 4 + y
    return lp


def bounds(num, den):
    """Descriptive percentile intervals from paired resampling of entire subjects."""
    rng = np.random.default_rng(421528)
    counts = rng.multinomial(len(num), np.full(len(num), 1 / len(num)), size=10000)
    w = counts @ den
    if not np.any(w):
        return (None, None, 0)
    z = (counts @ num)[w > 0] / w[w > 0]
    return *np.quantile(z, (0.025, 0.975)), len(z)


def rates(true, pred, length, run, p, q, natural_draws=False):
    aggregate = []
    kl = exact_kl(p, q, length)
    err = (pred - true) / LOG10
    mass = np.exp(true)
    if not natural_draws:
        np.testing.assert_allclose(
            (mass * (true - pred)).sum(-1) / length, kl, atol=1e-9
        )
    for label in ("draws",) if natural_draws else ("uniform", "weighted"):
        for threshold in (0, 8, 20):
            eligible = true < -threshold * LOG10
            if not eligible.any():
                continue
            w = mass * eligible if label == "weighted" else eligible.astype(float)
            den = w.sum(-1)
            num = (w * (np.abs(err) <= np.log10(2))).sum(-1)
            low, high, valid = bounds(num, den)
            measure = w.sum() / (len(true) if label == "weighted" else true.size)
            aggregate.append(
                dict(
                    run=run,
                    horizon=length,
                    weighting=label,
                    below=threshold,
                    n=eligible.sum(),
                    subjects=(den > 0).sum(),
                    share=measure,
                    kl=kl.mean(),
                    mean_log10=(w * true).sum() / LOG10 / w.sum(),
                    signed=(w * err).sum() / w.sum(),
                    mae=(w * np.abs(err)).sum() / w.sum(),
                    factor2=num.sum() / den.sum(),
                    low=low,
                    high=high,
                    bootstrap_valid=valid,
                )
            )
    return aggregate


def gains(before, after, q0, q1, run, h):
    x = after - before
    y = q1 - q0
    selected = x >= 3 * LOG10
    ok = np.abs(y - x) <= LOG2
    both = (np.abs(q1 - after) <= LOG2) & (np.abs(q0 - before) <= LOG2)
    den = selected.sum(-1)
    good = (ok & selected).sum(-1)
    low, high, valid = bounds(good, den)
    return dict(
        run=run,
        horizon=h,
        n=den.sum(),
        total=selected.size,
        subjects=(den > 0).sum(),
        factor2=ok[selected].mean() if selected.any() else None,
        triple=(ok & both)[selected].mean() if selected.any() else None,
        low=low,
        high=high,
        bootstrap_valid=valid,
        rms_decades=np.mean((y - x) ** 2) ** 0.5 / LOG10,
        null_decades=np.mean(x**2) ** 0.5 / LOG10,
    )


def include(name):
    return re.fullmatch(
        r"online(-[a-z]+)*-2048|l-(w|a|both|edges|no|wired|probe|logit|alllog|combined)-[123]|l-2048-(edges|together|narrow|wide)|l-n2048|rotate-\d+|flat-\d+-(big|small)",
        name,
    )


def summaries():
    rows, changes = [], []
    for folder, _, result in completed(["meta_eval"]):
        keys = [
            name
            for name in result
            if include(name) and result[name]["cfg"]["mode"] == "local"
        ]
        if not keys:
            continue
        ref = as_array(folder / "metrics-ground.npz")
        assert ref["case"][0] == "base"
        edit = ref["case"].tolist().index("large")
        take = ref["subject"] >= 96
        p0, p1 = ref["trans"][[0, edit]][:, take]
        codes = draw(p0, 32, 4096, 153219)
        truth = {h: (full(p0, h), full(p1, h)) for h in (4, 8)}
        sampled = {h: score(p0, codes, h) for h in (16, 32)}
        np.testing.assert_allclose(truth[4][0], ref["truth"][0, take], atol=1e-9)
        np.testing.assert_allclose(truth[4][1], ref["truth"][edit, take], atol=1e-9)
        for key in keys:
            arr = as_array(folder / f"metrics-{key}.npz", result[key]["result_sha"])
            q0, q1 = arr["trans"][[0, edit]][:, take]
            for h, (base, up) in truth.items():
                estimate = full(q0, h)
                changed = full(q1, h)
                if h == 4:
                    np.testing.assert_allclose(
                        estimate, arr["pred"][0, take], atol=1e-9
                    )
                    np.testing.assert_allclose(
                        changed, arr["pred"][edit, take], atol=1e-9
                    )
                rows.extend(rates(base, estimate, h, key, p0, q0))
                changes.append(gains(base, up, estimate, changed, key, h))
            for h, t in sampled.items():
                rows.extend(rates(t, score(q0, codes, h), h, key, p0, q0, True))
    table("markov_lengths", rows)
    table("markov_gains", changes)


if __name__ == "__main__":
    summaries()
