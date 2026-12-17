"""Postprocess only the previous training checkpoint's support, preserving its mass.

Run python -m research.greedy_local_correction from the repo root.
No change to estimator weights. The previous histogram is an extra input.
"""

from collections import Counter
import json
from pathlib import Path

import torch
from experiments.checkpoint_grid import greedy_fit
from experiments.rare_arc.qwen import native
from .greedy_grid_bounds import ROOT, SCRATCH, read
from .greedy_support_audit import metrics, N


def local_rates(model, prev_p, weight=1.0):
    """model and prev_p cover at least every event with positive previous count."""
    assert 0 <= weight <= 1 and abs(float(prev_p.sum()) - 1) < 1e-9
    mask = prev_p > 0
    support_mass = model[mask].sum()
    q = torch.where(mask, (1 - weight) * model + weight * support_mass * prev_p, model)
    assert (
        torch.equal(q[~mask], model[~mask]) and abs(float(q.sum() - model.sum())) < 1e-9
    )
    return q


@torch.inference_mode()
def score(net, memory, pairs):
    """Compute scores for evaluation plus all previous candidates, in small chunks."""
    v = torch.tensor(pairs, dtype=torch.long)
    pred = torch.zeros(len(v), dtype=torch.double)
    for i in range(5):
        key, inverse = v[:, : 1 + i].unique(dim=0, return_inverse=True)
        order = inverse.argsort()
        cuts = torch.searchsorted(inverse[order], torch.arange(0, len(key) + 64, 64))
        for j, b in enumerate(key.split(64)):
            take = order[cuts[j] : cuts[j + 1]]
            toks = torch.nn.functional.pad(b[:, 1:], (0, 5 - i))
            logits = net(memory, b[:, 0] * 8, toks, torch.full_like(b[:, 0], i))
            selected = inverse[take] - 64 * j
            pred[take] += (
                logits[selected, v[take, i + 1]].double()
                - logits.logsumexp(1)[selected].double()
            )
            del logits
        print("Finished position", i + 1, flush=True)
    return pred


def main():
    torch.set_num_threads(4)
    config = json.loads((SCRATCH / "config.json").read_text())
    w = read(ROOT / config["bank"] / "winners.pt")
    assert native.safe(w).all() and w.shape == (257, N, 5)
    raw = read(SCRATCH / "test.pt")
    train = [t // 8 for t in config["training"]]
    te = [t // 8 for t in config["testing"]]
    assert not set(train) & set(te)
    hist = {t: Counter(map(tuple, w[t].tolist())) for t in train}
    counts = {t: hist[max(j for j in train if j < t)] for t in te}
    # Test keys supply requests only. Neither test counts nor test support enter
    # the normalization, which uses all candidates from the previous histogram.
    target = list(map(tuple, raw["keys"].tolist()))
    pairs = sorted(set(target) | {(t, *path) for t in te for path in counts[t]})
    net, records = greedy_fit.restore(SCRATCH, ROOT)
    with torch.inference_mode():
        lp = score(net, net.memory(records), pairs)
    index = {k: i for i, k in enumerate(pairs)}
    diff = lp[[index[k] for k in target]] - raw["log_rates"].double()
    results = {}
    for t in te:
        take = raw["keys"][:, 0] == t
        actual = dict(
            zip(
                map(tuple, raw["keys"][take, 1:].tolist()), raw["counts"][take].tolist()
            )
        )
        assert Counter(map(tuple, w[t].tolist())) == actual
        paths = sorted(actual.keys() | counts[t].keys())
        prev = torch.tensor([counts[t][y] / N for y in paths], dtype=torch.double)
        p = torch.tensor([actual.get(y, 0) / N for y in paths], dtype=torch.double)
        q = lp[[index[(t, *y)] for y in paths]].exp()
        assert q.sum() <= 1.00001
        keep = p > 0
        pred = local_rates(q, prev)
        assert torch.equal(pred[prev == 0], q[prev == 0])
        results[t * 8] = dict(
            mass=float(q[prev > 0].sum()),
            before=metrics(p[keep], q[keep]),
            after=metrics(p[keep], pred[keep]),
        )
    agg = {}
    for k in ["before", "after"]:
        g = [r[k] for r in results.values()]
        agg[k] = dict(
            positive=sum(s["positive"] for s in g),
            within_two=sum(s["within_two"] for s in g),
            tv=sum(s["tv"] for s in g) / len(g),
            off_support=sum(s["off_support"] for s in g) / len(g),
            worst=max(s["max_factor"] for s in g),
            average_kl=sum(s["kl"] for s in g) / len(g),
        )
    report = dict(
        source="Unmodified CPU float32 estimator replay, same predictions outside previous support.",
        maximum_absolute_log_difference_vs_saved=float(diff.abs().max()),
        summary=agg,
        by_step=results,
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    print(agg, results[2048])


if __name__ == "__main__":
    main()
