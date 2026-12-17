"""Finite prompt-law audit, run with python -m research.greedy_grid_bounds."""

from collections import Counter
import json
import math
from pathlib import Path

import torch
from experiments.checkpoint_grid import greedy_fit

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
SCRATCH = ROOT / "checkpoint_grid_qwen_greedy_fit_1216b"
PAIR = ROOT / "checkpoint_grid_qwen_temp_fit_1216a"


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def stats(keys, counts, logq):
    p = counts.double() / 1024
    q = logq.double().exp()
    e = q.log() - p.log()
    i = int(e.abs().argmax())
    return dict(
        distinct=len(keys),
        within_two=int((e.abs() <= math.log(2)).sum()),
        prompt_fraction_within_two=float(p[e.abs() <= math.log(2)].sum() / p.sum()),
        median_factor=math.exp(float(e.abs().quantile(0.5))),
        max_log_error=float(e.abs().max()),
        max_under=float((-e.min()).exp()),
        max_over=float(e.max().exp()),
        max_absolute_positive=float((q - p).abs().max()),
        mean_tv=1 - float(torch.minimum(p, q).sum() / p.sum()),
        mean_off_support=1 - float(q.sum() / p.sum()),
        worst=dict(
            grid=int(keys[i, 0]), ids=keys[i, 1:].tolist(), p=float(p[i]), q=float(q[i])
        ),
    )


def audit(fit, bank):
    raw = read(fit / "test.pt")
    winners = read(bank / "winners.pt")
    arms = {"scratch": raw} if fit == SCRATCH else raw
    out = {}
    for arm, obj in arms.items():
        keys, counts, logq = (obj[k] for k in ("keys", "counts", "log_rates"))
        for step in keys[:, 0].unique():
            take = keys[:, 0] == step
            actual = Counter(map(tuple, winners[step].tolist()))
            assert actual == dict(
                zip(map(tuple, keys[take, 1:].tolist()), counts[take].tolist())
            )
            assert int(counts[take].sum()) == 1024
        end = keys[:, 0] == 256
        out[arm] = dict(
            all_test=stats(keys, counts, logq),
            final=stats(keys[end], counts[end], logq[end]),
        )
    return out


def architecture_bound():
    """Ideal real-arithmetic bound. The empirical target must be positive."""
    s = read(SCRATCH / "best.pt")["weights"]
    v = s["vocab_out.weight"].double()
    v -= v.mean(dim=0)
    A = s["readout.1.weight"].double()
    a = s["readout.0.weight"].double()
    b = s["readout.1.bias"].double() + A @ s["readout.0.bias"].double()
    D = A * a
    D -= D.mean(dim=1, keepdim=True)
    bias = v @ b
    r = torch.cat([(w @ D).norm(dim=1) for w in v.split(8192)]) * math.sqrt(len(a))
    low = float((bias - r).min())
    lse = float((bias + r).logsumexp(0))
    return dict(
        min_logit=low,
        logsumexp_upper=lse,
        absolute_log_error_positive=max(math.log(1024), 5 * (lse - low)),
    )


@torch.inference_mode()
def scratch_prefixes():
    net, records = greedy_fit.restore(SCRATCH, ROOT)
    memory = net.memory(records)
    obj = read(SCRATCH / "test.pt")
    final = obj["keys"][:, 0] == 256
    ys = obj["keys"][final, 1:].contiguous()
    p = obj["counts"][final].double() / 1024
    lp = obj["log_rates"][final].double()
    worst = int((lp - p.log()).abs().argmax())
    trace, missing, conditional_kl = [], [], []
    current = torch.ones(len(ys), dtype=torch.float64)
    reconstructed = torch.zeros_like(current)
    # Search zero-count outputs with larger absolute error than any positive one.
    # Upper bound each completion by its prefix probability in the CPU replay.
    cutoff = 0.019
    assert float((p - lp.exp()).abs().max()) > cutoff
    extra = {}
    for depth in range(5):
        groups = {}
        for i, row in enumerate(ys.tolist()):
            groups.setdefault(tuple(row[:depth]), []).append(i)
        todo = list(groups) + list(extra)
        next_extra = {}
        miss, cond = 0.0, 0.0
        for start in range(0, len(todo), 48):
            reqs = todo[start : start + 48]
            tokens = torch.tensor([list(pref) + [0] * (5 - depth) for pref in reqs])
            logits = net(
                memory,
                torch.full((len(reqs),), 2048),
                tokens,
                torch.full((len(reqs),), depth),
            )
            log_prob = logits.double().log_softmax(-1)
            for prefix, row in zip(reqs, log_prob):
                if prefix in groups:
                    ix = groups[prefix]
                    mass = float(current[ix[0]])
                    children = ys[ix, depth]
                    allowed = children.unique()
                    selected = row[children]
                    survival = float(row[allowed].exp().sum())
                    truth = (
                        torch.stack([p[ix][children == v].sum() for v in allowed])
                        / p[ix].sum()
                    )
                    term = float(
                        (
                            truth * (truth.log() - row[allowed] + math.log(survival))
                        ).sum()
                    )
                    miss -= float(p[ix].sum()) * math.log(survival)
                    cond += float(p[ix].sum()) * term
                    if worst in ix:
                        token = int(ys[worst, depth])
                        trace.append(
                            dict(
                                token=token,
                                p=float(truth[allowed == token].item()),
                                q=math.exp(float(row[token])),
                                support=survival,
                            )
                        )
                    current[ix] *= selected.exp()
                    reconstructed[ix] += selected
                else:
                    mass = extra[prefix]
                    allowed = None
                if mass > cutoff:
                    high = (row > math.log(cutoff / mass)).nonzero().flatten().tolist()
                    for v in high:
                        if allowed is None or v not in allowed:
                            next_extra[prefix + (v,)] = mass * math.exp(float(row[v]))
        missing.append(miss)
        conditional_kl.append(cond)
        extra = next_extra
    diff = float((lp - reconstructed).abs().max())
    # The saved test uses GPU bfloat16 autocast. Keep this CPU diagnostic separate.
    assert torch.isfinite(reconstructed).all()
    assert (
        abs(
            sum(missing)
            + sum(conditional_kl)
            - float((p * (p.log() - reconstructed)).sum())
        )
        < 1e-8
    )
    return dict(
        precision="CPU float32 forward, float64 softmax, diagnostic only",
        worst_steps=trace,
        worst_replayed_rate=float(current[worst]),
        worst_saved_rate=float(lp[worst].exp()),
        off_support_kl=missing,
        within_support_kl=conditional_kl,
        replay_max_log_difference=diff,
        screening_threshold=cutoff,
        zero_larger=list(extra.values()),
        replay_max_single_event_error=max(
            [float((p - current).abs().max()), *extra.values()]
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    results = audit(SCRATCH, ROOT / "checkpoint_grid_qwen_greedy_bank_1216a")
    results.update(audit(PAIR, ROOT / "checkpoint_grid_qwen_temp_bank_1216a"))
    results["scratch_analytic"] = architecture_bound()
    results["scratch_final_cpu_diagnostic"] = scratch_prefixes()
    print(json.dumps(results, indent=2))
