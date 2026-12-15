"""Compare four frozen interventions, and solve the independent conditional KL benchmark."""

from pathlib import Path
import os
import csv
import hashlib
import json
import numpy as np
from safetensors.numpy import load_file

OUT = Path(__file__).resolve().parents[2] / "artifacts/qwen-rate-edit-20261215"
ROOT = OUT / "exact"
CASES = ("tools", "phones", "stress", "common")
METHODS = ("previous", "output", "joint")


def ideal(name, meta, rates):
    # Five disjoint cells. Targets, named control, remaining siblings, outside.
    # Match the two achieved target rates. Hold both controls at baseline.
    with np.load(OUT / ("result" if name == "common" else "rare") / "logp.npz") as data:
        keys = data.files if name == "common" else [name]
        a = np.concatenate([data[k][:, 0, :4] for k in keys]).astype(float)
    w = np.concatenate(
        [
            np.load(OUT / "panel" / ((meta["prompt"] or k) + ".npz"))["count"]
            for k in keys
        ]
    )
    assert w.sum() == meta["heldout"]["n"]
    w = w / w.sum()
    v = np.exp(a)
    p = np.column_stack([v[:, :3], v[:, 3] - v[:, :3].sum(1), 1 - v[:, 3]])
    r = w @ p
    assert (p > 0).all()
    np.testing.assert_allclose(
        r[:3], meta["heldout"]["rates"][0][:3], rtol=2e-5, atol=0
    )
    target = r.copy()
    target[:2] = rates[:2]
    target[3] -= (target - r).sum()
    h = 1 - r / target
    for i in range(20):
        # Find the context-specific normalizer of p / (1 + u - h).
        lo = np.full(len(p), h.max() - 1)
        hi = lo + 1
        for _ in range(55):
            u = (lo + hi) / 2
            delta = h - u[:, None]
            pos = (p * (delta / (1 - delta))).sum(1) > 0
            lo = np.where(pos, u, lo)
            hi = np.where(pos, hi, u)
        y = 1 / (1 + u[:, None] - h)
        grad = (target - r) - w @ (p * (y - 1))
        err = max(abs(grad[:-1] / target[:-1]))
        if err < 2e-12:
            break
        t = p * y**2
        q = t[:, :-1]
        H = np.diag(w @ q) - q.T @ (q * (w / t.sum(1))[:, None])
        h[:-1] += np.linalg.solve(H, grad[:-1])
    assert err < 1e-9 and np.max(abs((p * y).sum(1) - 1)) < 1e-11 and y.min() > 0
    return dict(
        ideal_low=y[:, 3].min(),
        ideal_high=y[:, 3].max(),
        ideal_mass_factor=target[3] / r[3],
        ideal_event_kl=w @ (p * (y - 1 - np.log(y))).sum(1),
    )


def full_summary():
    with np.load(ROOT / "all_histories.npz") as t:
        counts = t["counts"]
        d = t["drift"].astype(float)
    assert d.shape == (counts.sum(), 48, 4, 3, 2)
    assert np.isfinite(d).all() and d.min() > -1e-10
    # Average within positions and prompt first, as in the original drift probe.
    blocks = np.split(d, counts.cumsum()[:-1])
    prompt_means = np.stack([block.mean(0) for block in blocks])
    # Keep every prediction position in a response together. Stratify by
    # fixed prompt. This measures trajectory variation for a given edit.
    variances = []
    for block in blocks:
        response = (block[:, :3].mean(1) + block[:, 3:].mean(1)) / 2
        delta = response[:, :, :1] - response
        variances.append(delta.var(0, ddof=1) / len(block))
    se = np.sqrt(np.sum(variances, axis=0)) / len(blocks)
    early = prompt_means[:, :3].mean(1)
    late = prompt_means[:, 3:].mean(1)
    return counts, 0.5 * (early + late), early, late, prompt_means.mean(1), se


def verify(name):
    path = ROOT / name
    m = json.loads((path / "result.json").read_text())
    weights = load_file(path / "edited.safetensors")
    assert m["hashes"] == {
        k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in weights.items()
    }
    assert weights["lm_head.row_indices"].tolist() == m["prefix"] + m["tails"]
    a = json.loads((OUT / "natural" / name / "result.json").read_text())
    assert a["original_sha256"] == m["original_sha256"]
    assert m["prompts"] == a["prompts"]
    assert m["heldout"]["n"] == a["heldout"]["n"]
    hist = m["training"]
    h = next(t for t in hist if t["stage"] == "joint")
    assert max(h["max_log_error"], hist[-1]["max_log_error"]) < 0.001
    assert max(m["validation_log_error"]) < 0.0005
    with np.load(path / "measures.npz") as t:
        vals, drift = t["marginal"], t["drift"]
    with np.load(OUT / "natural" / name / "measures.npz") as t:
        old = t["marginal"]
        np.testing.assert_allclose(vals[0], old[0], rtol=0.0005, atol=0)
        drift = np.concatenate([t["drift"][:, -1:], drift], 1)
    np.testing.assert_allclose(
        np.c_[vals[:, m["tails"]], vals.sum(1)],
        m["heldout"]["rates"],
        rtol=1e-6,
        atol=0,
    )
    vals = np.stack([vals[0], old[-1], vals[1], vals[2]])
    assert (vals > 0).all() and np.isfinite(vals).all()
    print(
        name,
        "largest training log error",
        max(h["max_log_error"], hist[-1]["max_log_error"]),
        "KL before and after joint",
        h["kl"],
        hist[-1]["kl"],
        "penalized cost",
        h["objective"],
        hist[-1]["objective"],
    )
    return m, vals, drift.astype(float).mean(0)


def summarize(name, full=None):
    m, vals, probe = verify(name)
    rates = np.c_[vals[:, m["tails"]], vals.sum(1)]
    factors = rates / rates[0]
    valid = np.ones(vals.shape[1], bool)
    valid[m["tails"]] = False
    ix = np.argsort(np.where(valid, vals[0], -1))[-1000:][::-1]
    ratios = vals[:, ix] / vals[0, ix]
    comps = vals[:, valid]
    norm = comps / comps.sum(1, keepdims=True)
    siblings = 0.5 * abs(norm - norm[0]).sum(1)
    rel = norm / norm[0]
    mix_kl = ((rel - 1 - np.log(rel)) * norm[0]).sum(1)
    rows = []
    for i, method in enumerate(METHODS, 1):
        change = ratios[i]
        log = np.abs(np.log(change))
        row = dict(
            case=name,
            method=method,
            rows=m["heldout"]["n"],
            raise_factor=factors[i, 0],
            lower_factor=factors[i, 1],
            prefix=factors[i, 3],
            control=factors[i, 2],
            contrast=np.log(factors[i, 0] / factors[i, 1]),
            probe_kl=probe[i - 1, 0],
            probe_tv=probe[i - 1, 1],
            top1000_mean_abs_log=log.mean(),
            top1000_over_10pct=int((abs(change - 1) > 0.1).sum()),
            top1000_largest_abs_pct=100 * abs(change - 1).max(),
            top1000_low=change.min(),
            top1000_high=change.max(),
            other_mass_factor=comps[i].sum() / comps[0].sum(),
            other_normalized_tv=siblings[i],
            other_normalized_kl=mix_kl[i],
            marginal_excess_kl=mix_kl[i] * comps[0].sum(),
        )
        if full is not None:
            counts, both, early, late, uniform, se = full
            c = CASES.index(name)
            idx = (slice(None), c, i - 1)
            row.update(
                histories=48 * counts.sum(),
                kl=both[idx].mean(0)[0],
                tv=both[idx].mean(0)[1],
                early_kl=early[idx].mean(0)[0],
                late_kl=late[idx].mean(0)[0],
                uniform_kl=uniform[idx].mean(0)[0],
                uniform_tv=uniform[idx].mean(0)[1],
                prompts_less_kl=int((both[idx][:, 0] < both[:, c, 0, 0]).sum()),
                paired_kl_reduction_se=se[c, i - 1, 0],
                paired_tv_reduction_se=se[c, i - 1, 1],
            )
        if method == "joint":
            row.update(ideal(name, m, rates[i]))
        rows.append(row)
        print(
            method,
            {k: round(float(row[k]), 9) for k in row if k not in ["case", "method"]},
        )
    return rows, ix, vals[:, ix]


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(
        str(Path(os.environ.get("RATE_DATA", "data")) / "qwen/tokenizer.json")
    )
    full = full_summary()
    rows, neighbors, by_prompt, rates = [], [], [], []
    for c, name in enumerate(CASES):
        out, ids, neighbor_rates = summarize(name, full)
        rows += out
        meta = json.loads((ROOT / name / "result.json").read_text())
        original = json.loads((OUT / "natural" / name / "result.json").read_text())
        panel = meta["heldout"]
        oldpanel = original["heldout"]
        for pid in [*panel["by_prompt"], "pooled"]:
            curr = panel if pid == "pooled" else panel["by_prompt"][pid]
            prev = oldpanel if pid == "pooled" else oldpanel["by_prompt"][pid]
            np.testing.assert_allclose(
                curr["rates"][0], prev["rates"][0], rtol=0.0005, atol=0
            )
            for j, label in enumerate(
                meta["labels"] + [" ".join(meta["labels"][0].split(" ")[:-1])]
            ):
                before = curr["rates"][0][j]
                values = [
                    prev["rates"][-1][j],
                    curr["rates"][1][j],
                    curr["rates"][2][j],
                ]
                rates.append(
                    dict(
                        case=name,
                        prompt=pid,
                        rows=curr.get("rows", curr.get("n")),
                        event=label,
                        role=("raise", "lower", "control", "prefix")[j],
                        before=before,
                        **dict(zip(METHODS, values)),
                        **{k + "_factor": v / before for k, v in zip(METHODS, values)},
                    )
                )
        for i, tok in enumerate(ids):
            seq = meta["prefix"] + [int(tok)]
            neighbors.append(
                dict(
                    case=name,
                    token_ids=" ".join(map(str, seq)),
                    completion=tokenizer.decode(seq, skip_special_tokens=False),
                    before=neighbor_rates[0, i],
                    **{
                        method + "_factor": neighbor_rates[j, i] / neighbor_rates[0, i]
                        for j, method in enumerate(METHODS, 1)
                    },
                )
            )
        for p, pid in enumerate(meta["prompts"]):
            for i, method in enumerate(METHODS):
                by_prompt.append(
                    dict(
                        case=name,
                        prompt=pid,
                        method=method,
                        test_rows=full[0][p],
                        kl=full[1][p, c, i, 0],
                        tv=full[1][p, c, i, 1],
                        early_kl=full[2][p, c, i, 0],
                        late_kl=full[3][p, c, i, 0],
                    )
                )
    write(ROOT / "comparison.csv", rows)
    write(ROOT / "neighbors.csv", neighbors)
    write(ROOT / "by_prompt.csv", by_prompt)
    write(ROOT / "rates.csv", rates)


if __name__ == "__main__":
    main()
