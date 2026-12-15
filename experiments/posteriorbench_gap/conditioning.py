"""Read-only tests of context use on sampled50 dev rows. No test labels or updates."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .model import Estimator, masks
from .train import load_bank
from .prepare import check_bank


@contextmanager
def normalize_sources(model, part="both"):
    """Apply a temporary intervention to K, V or both without changing saved weights."""
    if model.cfg.normalize_exchange or part not in ("keys", "values", "both"):
        raise ValueError("Use a raw-exchange model and select keys, values or both")

    def normalize(module, args, output):
        (source,) = args
        norm = F.layer_norm(source, (source.size(-1),))
        projected = F.linear(norm, module.weight, module.bias)
        if part == "both":
            return projected
        k, v = output.chunk(2, -1)
        nk, nv = projected.chunk(2, -1)
        return torch.cat((nk, v) if part == "keys" else (k, nv), dim=-1)

    hooks = [
        block.exchange.kv.register_forward_hook(normalize)
        for stack in (model.fwd, model.bwd)
        for block in stack.blocks
    ]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def rms(x):
    return float(x.square().mean().sqrt())


def distribution(head, state):
    """Evaluate every token exactly, including any incomplete final group."""
    high = head.group(state).double().softmax(1)
    low = head.token(state[:, None, :] + head.key.weight[None, :, :]).double()
    low.flatten(1)[:, head.vocab :] = -torch.inf
    return (high[:, :, None] * low.softmax(-1)).flatten(1)[:, : head.vocab]


@torch.inference_mode()
def common_prefix_tv(model, train):
    """Compare the two most common train prefixes of lengths one and two."""
    n = model.cfg.inputs
    rows = train[:, n:].tolist()
    out = []
    for length in (1, 2):
        top = Counter(tuple(r[:length]) for r in rows).most_common(2)
        if len(top) < 2 or model.cfg.outputs <= length:
            continue
        ids = train.new_zeros((2, model.cfg.length))
        hidden = torch.ones_like(ids, dtype=torch.bool)
        empirical = []
        for i, (prefix, count) in enumerate(top):
            ids[i, n : n + length] = train.new_tensor(prefix)
            hidden[i, n : n + length] = False
            hits = Counter(r[length] for r in rows if tuple(r[:length]) == prefix)
            empirical.append({k: v / count for k, v in hits.items()})
        a, b = empirical
        p, q = distribution(model.head, model(ids, hidden)[:, n + length])
        out.append(
            dict(
                prefixes=top,
                model_tv=float((p - q).abs().sum() / 2),
                sample_tv=sum(
                    abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()
                )
                / 2,
            )
        )
    return out


@torch.inference_mode()
def layer_profile(model, rows, visible=2):
    """Trace the same target position across different prefixes, using the real forward."""
    n = model.cfg.inputs
    j = n + visible
    mask = torch.ones_like(rows, dtype=torch.bool)
    mask[:, n:j] = False
    profile = []

    def record(x):
        # Compare directions after removing the common scale of the residual.
        norm = F.layer_norm(x, (x.size(-1),))
        profile.append(
            dict(
                depth=len(profile),
                rms=rms(x),
                context=rms(norm[:, j].std(dim=0, correction=0)),
                position=rms(norm[:, j:].std(dim=1, correction=0)),
            )
        )

    hooks = []

    def capture_forward(module, args):
        nonlocal forward
        forward = args[0]

    def capture_backward(module, args):
        record(torch.cat((forward, args[0]), dim=-1))

    forward = None
    for a, z in zip(model.fwd.blocks, model.bwd.blocks, strict=True):
        hooks.append(a.local_norm.register_forward_pre_hook(capture_forward))
        hooks.append(z.local_norm.register_forward_pre_hook(capture_backward))
    hooks.append(
        model.readout.register_forward_pre_hook(lambda _, args: record(args[0]))
    )
    try:
        state = model(rows, mask)
        profile[-1]["readout_context"] = rms(state[:, j].std(dim=0, correction=0))
    finally:
        for h in hooks:
            h.remove()
    return profile


@torch.inference_mode()
def forward_panel(model, rows, batch=32):
    """Reproduce validation_panel and pair each query with a different row's prefix."""
    n, m = model.cfg.inputs, model.cfg.outputs
    ix = torch.arange(len(rows) * 2)
    r = ix % len(rows)
    t = (r + (ix // len(rows)) * (m // 2)) % m
    j = t + n
    donor = (r + len(rows) // 2) % len(rows)
    target = rows[r, j]
    pos = torch.arange(n + m)
    hidden = (pos < n) | (pos >= j[:, None])

    # Reuse one state for duplicate evidence, including the empty context.
    def score(ids):
        evidence, back = ids.masked_fill(hidden, -1).unique(dim=0, return_inverse=True)
        states = []
        for part in evidence.split(batch):
            mask = part < 0
            loc = n + (~mask).sum(1)
            states.append(model(part, mask)[torch.arange(len(part)), loc])
        return model.head.logp(torch.cat(states)[back], target).double()

    true = score(rows[r])
    shuffled = score(rows[donor])
    empty = torch.ones_like(rows[:1], dtype=torch.bool)
    base = model(rows[:1], empty)[0, j]
    blank = model.head.logp(base, target).double()

    def summarize(tensor):
        return float((tensor / t.bincount(minlength=m)[t]).sum() / m)

    return dict(
        nll=summarize(-true),
        shuffled_nll=summarize(-shuffled),
        empty_nll=summarize(-blank),
        mean_abs_delta=summarize((true - shuffled).abs()),
        gain=summarize(true - shuffled),
    )


@torch.inference_mode()
def subset_panel(model, rows, batch=32):
    """Use training-style scattered masks with the first token hidden, so no tape."""
    g = torch.Generator().manual_seed(137)
    hidden = masks(model.cfg, len(rows), g, mode="permutation")
    keep = hidden[:, 0] & ~hidden.all(1)
    labels, mask = rows[keep], hidden[keep]

    def loss(x):
        pieces = []
        for ix in torch.arange(len(x)).split(batch):
            state = model(x[ix], mask[ix])
            prob = model.head.logp(state, labels[ix])
            pieces.append(-(prob.double() * mask[ix]).sum(1) / mask[ix].sum(1))
        return torch.cat(pieces)

    true = loss(labels)
    shuffled = loss(rows.roll(len(rows) // 2, 0)[keep])
    return dict(
        rows=len(labels),
        nll=float(true.mean()),
        shuffled_nll=float(shuffled.mean()),
        gain=float((shuffled - true).mean()),
        mean_abs_delta=float((shuffled - true).abs().mean()),
    )


def matched_dev(panel, step):
    """Compare alternate prompts and alternate prefixes on the same dev draws.

    The panel only contains observed events. Match on target and position,
    excluding the true context from each uniform alternative distribution.
    """
    scores = panel["scores"][str(step)]
    events = {
        (pid, tuple(ids)): (lp, count)
        for (ids, count, _, pid, _), lp in zip(panel["events"], scores, strict=True)
    }
    if len(events) != len(scores):
        raise ValueError("Duplicate dev events")
    by_prompt, by_prefix = defaultdict(list), defaultdict(list)
    factors = {}
    for (pid, ids), (lp, _) in events.items():
        factor = lp - (events[pid, ids[:-1]][0] if len(ids) > 1 else 0)
        factors[pid, ids] = factor
        by_prompt[ids].append(factor)
        by_prefix[pid, len(ids), ids[-1]].append(factor)

    result = {}
    for (pid, ids), (lp, count) in events.items():
        k = len(ids)
        alternatives = {"prompt": by_prompt[ids]}
        if k > 1:
            alternatives["prefix"] = by_prefix[pid, k, ids[-1]]
        if any(len(group) < 2 for group in alternatives.values()):
            continue
        row = result.setdefault(k, Counter())
        row["draws"] += count
        row["events"] += 1
        for label, group in alternatives.items():
            # Self contributes zero, including when two predictions are tied.
            delta = [factors[pid, ids] - other for other in group]
            row[label + "_gain"] += count * sum(delta) / (len(group) - 1)
            row[label + "_abs_change"] += (
                count * sum(map(abs, delta)) / (len(group) - 1)
            )
    return {
        k: {
            name: value if name in ("draws", "events") else value / row["draws"]
            for name, value in row.items()
        }
        for k, row in sorted(result.items())
    }


def check(run, intervention=False, profile_only=False, split_kv=False, matched=False):
    if matched:
        if intervention or profile_only or split_kv:
            raise ValueError("Use --matched-dev alone to compare published scores")
        panel = json.loads((run / "dashboard_rates.json").read_text())["dev"]
        if "lengths" not in panel:
            raise ValueError("Matched prompt comparisons require a shared run")
        for step in sorted(map(int, panel["scores"])):
            print(step, json.dumps(matched_dev(panel, step), allow_nan=False))
        return
    bank = load_bank(run.parent / "bank.pt")
    rows = bank["tokens"][bank["splits"]["dev"][:, 1]]
    saved = torch.load(
        run / "best.pt", weights_only=True, map_location="cpu", mmap=True
    )
    check_bank(bank, saved)
    model = Estimator.restore(saved)
    print(run.name, "step", saved["step"], flush=True)

    def probe():
        profile = layer_profile(model, rows[:32])
        print("layers", json.dumps(profile[::4]), flush=True)
        train = bank["tokens"][bank["splits"]["train"][:, 1]]
        print(
            "common prefix TV", json.dumps(common_prefix_tv(model, train)), flush=True
        )
        if not profile_only:
            scores = forward_panel(model, rows)
            print("dev", json.dumps(scores), flush=True)
            print("subset", json.dumps(subset_panel(model, rows)), flush=True)
            return scores["nll"]

    nll = probe()
    if not profile_only:
        log = [json.loads(x) for x in (run / "history.jsonl").read_text().splitlines()]
        logged = next(r["dev_output_nats"] for r in log if r["step"] == saved["step"])
        print("dev replay error", nll - logged, flush=True)
    if intervention:
        print("source normalization intervention", flush=True)
        with normalize_sources(model):
            probe()
    if split_kv:
        for part in ("keys", "values"):
            with normalize_sources(model, part):
                print(part, json.dumps(layer_profile(model, rows[:32])[-1]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "--matched-dev",
        dest="matched",
        action="store_true",
        help="Measure prompt and prefix sensitivity from shared dev panels",
    )
    p.add_argument("--intervention", action="store_true")
    p.add_argument("--profile-only", action="store_true")
    p.add_argument(
        "--split-kv",
        action="store_true",
        help="Isolate key and value scaling in the layer trace",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    check(**vars(args))
