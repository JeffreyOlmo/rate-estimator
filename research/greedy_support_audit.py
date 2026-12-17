"""Check support and rate stability on the original from-scratch greedy panel.

Run python -m research.greedy_support_audit
Training counts are an extra resource. Only diagnostic oracles read test support.
"""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import torch
from experiments.checkpoint_grid import greedy_fit
from experiments.rare_arc.qwen import native
from .greedy_grid_bounds import SCRATCH, ROOT, read

N = 1024
OUT = Path(__file__).with_suffix(".json")


def metrics(p, q):
    """Inputs aligned to positive outcomes. Probability missing from q is off support."""
    p, q = p.double(), q.double()
    assert (
        p.min() > 0 and q.min() >= 0 and q.sum() <= 1 + 1e-5 and abs(p.sum() - 1) < 1e-8
    )
    e = (q.log() - p.log()).abs()
    half = e <= math.log(2) + 1.0e-10
    ordered = e.sort().values
    mid = (ordered[(len(p) - 1) // 2] + ordered[len(p) // 2]) / 2

    def factor(z):
        return float(z.exp()) if z.isfinite() else None

    return dict(
        positive=len(p),
        within_two=int(half.sum()),
        prompt_within_two=float(p[half].sum()),
        median_factor=factor(mid),
        max_factor=factor(e.max()),
        missed=int((q == 0).sum()),
        max_under=factor((p.log() - q.log()).max()),
        max_over=float((q / p).max()),
        off_support=max(0, 1 - float(q.sum())),
        tv=1 - float(torch.minimum(p, q).sum()),
        kl=float((p * (p.log() - q.log())).sum()) if q.min() > 0 else None,
    )


def children(keys):
    edges = defaultdict(set)
    for y in keys:
        for i, v in enumerate(y):
            edges[y[:i]].add(v)
    return edges


def candidate_memory(counts, training, t):
    """Use only strictly earlier training checkpoints. No validation or test counts."""
    prior = [i for i in training if i < t]
    peak = Counter()
    for i in prior:
        for y, n in counts[i].items():
            peak[y] = max(peak[y], n)
    return counts[max(prior)], peak


def memory_rate(model_rate, last, peak, Z):
    """Full-sequence probability for a query. last and peak are counts, Z sums peaks."""
    return 0.8 * last / N + 0.1 * peak / Z + 0.1 * model_rate


class Bigram:
    """Past outputs only. Back off from pairs to single-token frequencies to uniform."""

    def __init__(self):
        self.tokens = Counter()
        self.next = defaultdict(Counter)
        self.out = Counter()
        self.total = 0

    def update(self, counts):
        for path, n in counts.items():
            prev = None
            for v in path:
                self.total += n
                self.tokens[v] += n
                self.next[prev][v] += n
                self.out[prev] += n
                prev = v

    def probability(self, path):
        prev = None
        ans = 1.0
        for v in path:
            base = 0.9 * self.tokens[v] / self.total + 0.1 / native.V
            if self.out[prev]:
                base = 0.9 * self.next[prev][v] / self.out[prev] + 0.1 * base
            ans *= base
            prev = v
        return ans


def panel(w, train, test, raw):
    counts = [Counter(map(tuple, row.tolist())) for row in w]
    by_step = {}
    full_train = set().union(*(counts[j].keys() for j in train))
    subsets = defaultdict(list)
    bigram = Bigram()
    used = 0
    for t in test:
        while used < len(train) and train[used] < t:
            bigram.update(counts[train[used]])
            used += 1
        last, peak = candidate_memory(counts, train, t)
        ix = raw["keys"][:, 0] == t
        ys = list(map(tuple, raw["keys"][ix, 1:].tolist()))
        assert dict(zip(ys, raw["counts"][ix].tolist())) == counts[t]
        p = raw["counts"][ix].double() / N
        q = raw["log_rates"][ix].double().exp()
        nt = torch.tensor([last[y] for y in ys], dtype=torch.double)
        hi = torch.tensor([peak[y] for y in ys], dtype=torch.double)
        Z = sum(peak.values())
        mixture = memory_rate(q, nt, hi, Z)
        old = hi > 0
        kappa = float((N * p[old] / hi[old]).max()) if old.any() else None
        under_factors = p / mixture
        assert (under_factors[old] <= Z * kappa / (N * 0.1) + 1.0e-9).all()
        new = ~old
        never = torch.tensor([y not in full_train for y in ys])
        backed = torch.tensor([bigram.probability(y) for y in ys], dtype=p.dtype)
        variants = {
            "network": q,
            "previous": nt / N,
            "peak_only": hi / Z,
            "network_previous": 0.9 * nt / N + 0.1 * q,
            "memory": mixture,
            "counts_only": 0.9 * nt / N + 0.1 * hi / Z,
            "uniform_floor": 0.8 * nt / N + 0.1 * old.double() / len(peak) + 0.1 * q,
            "with_bigram": 0.7 * nt / N
            + 0.1 * old.double() / len(peak)
            + 0.1 * q
            + 0.1 * backed,
        }
        recent = nt > 0
        for group, mask in [
            ("previous_positive", recent),
            ("earlier_only", old & ~recent),
            ("absent_from_past", new),
            ("absent_from_all_training", never),
        ]:
            if mask.any():
                for name, pred in variants.items():
                    if name in ("network", "uniform_floor", "memory", "with_bigram"):
                        subsets[group, name].append((p[mask], pred[mask]))
        by_step[t * 8] = dict(
            last_step=max(i for i in train if i < t) * 8,
            train_union=len(peak),
            sum_peaks=Z,
            last_coverage=int(recent.sum()),
            last_mass=float(p[recent].sum()),
            new=int(new.sum()),
            new_mass=float(p[new].sum()),
            new_within_two=int(((q[new] / p[new]).log().abs() <= math.log(2)).sum()),
            known_within_two=int(((q[old] / p[old]).log().abs() <= math.log(2)).sum()),
            kappa_seen=kappa,
            conditional_under_bound=Z * kappa / (N * 0.1),
            known_max_under=float(under_factors[old].max()),
            largest_singleton_loss=float((p[p == 1 / N] / mixture[p == 1 / N]).max())
            if (p == 1 / N).any()
            else None,
            policy={name: metrics(p, pred) for name, pred in variants.items()},
        )
    agg = {}
    rows = list(by_step.values())
    for name in rows[0]["policy"]:
        group = [s["policy"][name] for s in rows]
        agg[name] = dict(
            positive=sum(g["positive"] for g in group),
            within_two=sum(g["within_two"] for g in group),
            missed=sum(g["missed"] for g in group),
            mean_tv=sum(g["tv"] for g in group) / len(group),
            mean_off_support=sum(g["off_support"] for g in group) / len(group),
            prompt_within_two=sum(g["prompt_within_two"] for g in group) / len(group),
            max_factor=None
            if any(g["missed"] for g in group)
            else max(g["max_factor"] for g in group),
        )
    breakdown = defaultdict(dict)
    for (group, name), items in subsets.items():
        truth, q = map(torch.cat, zip(*items))
        err = (q.log() - truth.log()).abs()
        breakdown[group][name] = dict(
            n=len(err),
            within_two=int((err <= math.log(2) + 1e-10).sum()),
            median_factor=float(err.quantile(0.5).exp()),
            max_factor=float(err.max().exp()),
            prompt_mass=float(truth.sum()) / len(test),
        )
    return dict(
        breakdown=breakdown,
        all=agg,
        coverage=dict(
            novel=sum(s["new"] for s in rows),
            novel_prompt_fraction=sum(s["new_mass"] for s in rows) / len(rows),
            complete_steps=sum(s["new"] == 0 for s in rows),
            novel_within_two=sum(s["new_within_two"] for s in rows),
            largest_kappa_seen=max(s["kappa_seen"] for s in rows),
        ),
        by_step=by_step,
    )


@torch.inference_mode()
def check_prefixes(w, train, raw):
    net, records = greedy_fit.restore(SCRATCH, ROOT)
    memory = net.memory(records)
    end = raw["keys"][:, 0] == 256
    ys = raw["keys"][end, 1:].tolist()
    p = raw["counts"][end].double() / N
    saved = raw["log_rates"][end].double()
    history = children(set(map(tuple, w[train].flatten(0, 1).tolist())))
    true = children(list(map(tuple, ys)))
    qlog = torch.zeros(len(p), 5, dtype=torch.float64)
    temps = {t: torch.zeros_like(qlog) for t in [0.8, 1.25]}
    oracle = torch.zeros_like(qlog)
    prior = torch.zeros_like(qlog)
    ref = torch.zeros_like(qlog)
    for i in range(5):
        groups = defaultdict(list)
        for j, y in enumerate(ys):
            groups[tuple(y[:i])].append(j)
        keys = list(groups)
        for b in range(0, len(keys), 48):
            prefix = keys[b : b + 48]
            x = torch.tensor([list(u) + [0] * (5 - i) for u in prefix])
            scores = net(
                memory,
                torch.full((len(prefix),), 2048),
                x,
                torch.full((len(prefix),), i),
            )
            logsoft = scores.double().log_softmax(-1)
            for temp, vals in temps.items():
                scaled = (scores.double() / temp).log_softmax(-1)
                for u, lq in zip(prefix, scaled):
                    ix = groups[u]
                    vals[ix, i] = lq[[ys[j][i] for j in ix]]
            for u, row in zip(prefix, logsoft):
                L = list(true[u])
                prior_tokens = list(history[u])
                ix = groups[u]
                target = [ys[j][i] for j in ix]
                mass = p[ix].sum()
                ref[ix, i] = (
                    torch.tensor(
                        [sum(float(p[j]) for j in ix if ys[j][i] == v) for v in target],
                        dtype=p.dtype,
                    ).log()
                    - mass.log()
                )
                qlog[ix, i] = row[target]
                oracle[ix, i] = row[target] - row[L].logsumexp(0)
                if not prior_tokens:
                    prior[ix, i] = row[target]
                else:
                    prior[ix, i] = torch.where(
                        torch.tensor([v in history[u] for v in target]),
                        row[target] - row[prior_tokens].logsumexp(0),
                        -torch.inf,
                    )
    assert torch.allclose(ref.sum(-1), p.log(), atol=1e-9)
    assert abs(float(oracle.sum(-1).exp().sum()) - 1) < 1e-8
    leak = (oracle - qlog).sum(-1)
    allocation = (ref - oracle).sum(-1)
    assert torch.allclose(leak + allocation, p.log() - qlog.sum(-1))
    tol = math.log(2) / 2
    results = {}
    for name, lq in [
        ("network", qlog),
        *((f"temperature_{temp}", vals) for temp, vals in temps.items()),
        ("history_prefix_mask", prior),
        ("oracle_prefix_mask", oracle),
    ]:
        q = lq.sum(-1).exp()
        results[name] = metrics(p, q)
        if name == "network":
            results["oracle_joint_mask"] = metrics(p, q / q.sum())
    return dict(
        precision="Independent CPU float32 forward and float64 softmax. Oracle rows require final support.",
        max_delta_from_saved=float((qlog.sum(-1) - saved).abs().max()),
        leak_pass=int((leak <= tol).sum()),
        allocation_pass=int((allocation.abs() <= tol).sum()),
        both_pass=int(((leak <= tol) & (allocation.abs() <= tol)).sum()),
        leak_alone_over_log2=int((leak > math.log(2)).sum()),
        leakage_KL=float(p @ leak),
        allocation_KL=float(p @ allocation),
        history_branch_coverage=bool(torch.isfinite(prior).all()),
        policy=results,
    )


def main():
    torch.set_num_threads(4)
    run = json.loads((SCRATCH / "config.json").read_text())
    assert run["query_activations"] is False
    train, va, test = [list(map(int, k.tolist())) for k in greedy_fit.splits()]
    for k, steps in zip(["training", "validation", "testing"], [train, va, test]):
        assert run[k] == [t * 8 for t in steps]
    w = read(ROOT / run["bank"] / "winners.pt")
    assert w.shape == (257, N, 5) and native.safe(w).all()
    raw = read(SCRATCH / "test.pt")
    report = panel(w, train, test, raw)
    report["cpu_final"] = check_prefixes(w, train, raw)
    OUT.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
