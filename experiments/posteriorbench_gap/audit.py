"""Read-only checks of the PosteriorBench dashboard's saved models and rate panels.

Run python -m experiments.posteriorbench_gap.audit ROOT from the repository root.
Pass --source PATH to verify shared-prompt runs against the original response files.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch

from .model import Estimator, masks
from .prepare import SPLITS, check_bank
from .train import fit_settings, load_bank, validation


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def probe_masks(n, m):
    """All short masks. For long horizons include every scoring cut and interior gaps."""
    pos = torch.arange(n + m)
    if m <= 3:

        def intervals(segment):
            return [torch.zeros_like(pos, dtype=torch.bool)] + [
                (pos >= i) & (pos <= j) for i in segment for j in segment if j >= i
            ]

        return torch.stack(
            [
                x | y
                for x in intervals(range(n))
                for y in intervals(range(n, n + m))
                if (x | y).any()
            ]
        )
    return torch.stack(
        [(pos < n) | (pos >= n + j) for j in range(m)]
        + [(pos == 1) | (pos == n + 1), pos == n + 2, pos == n + m - 1]
    )


@torch.inference_mode()
def check_graph(model, bank):
    """Challenge all three roles with out-of-vocabulary IDs and unusable states."""
    cfg = model.cfg
    require(
        set(model.fwd.parameters()).isdisjoint(model.bwd.parameters()), "Tied stacks"
    )
    require(model.taps == list(range(cfg.native_depth)), "Missing native depths")
    tokens, splits = bank["tokens"], bank["splits"]
    train = splits["train"][:, 1]
    histories = tokens[splits["discovery"][:2, 1], : cfg.inputs].reshape(1, -1)
    probes = probe_masks(cfg.inputs, cfg.outputs)
    for hidden in probes.split(8):
        key = train[torch.arange(len(hidden)) % len(train)]
        ids = tokens[key]
        if "prefix_index" in bank:
            # Deliberately supply a full tape even if training stores sparse prefixes.
            tape = bank["tape"][bank["prefix_index"][key]]
            tape = torch.cat((tape, tape.repeat(1, 1, cfg.outputs // 2, 1)), dim=2)
        else:
            tape = bank["tape"][key]
        history = histories.expand(len(ids), -1)
        expected = model(ids, hidden, tape, history)
        poison = tape.masked_fill((hidden.cumsum(1) > 0)[:, None, :, None], torch.nan)
        changed = model(ids.masked_fill(hidden, -1), hidden, poison, history)
        torch.testing.assert_close(expected, changed, rtol=0, atol=0)
        isolated = model(ids, hidden, tape)
        torch.testing.assert_close(
            expected[-len(ids) :], isolated, atol=2e-5, rtol=1e-5
        )
        terms = -model.head.logp(expected, ids.repeat(3, 1))
        target = hidden.repeat(3, 1)
        mean = ((terms * target).sum(1) / target.sum(1)).mean()
        torch.testing.assert_close(model.loss(ids, hidden, tape, history), mean)
    return len(probes)


def check_sampler(folder, saved, cfg, bank):
    """Replay the actual CPU mask stream, including any earlier stage of a resumed fit."""
    s = saved["settings"]
    rng = torch.Generator().manual_seed(s["seed"] + 2)
    draw = torch.Generator().manual_seed(s["seed"] + 1)
    last = load(folder / "last.pt") if (folder / "last.pt").exists() else None
    steps = last["step"] if last is not None else saved["step"]
    batch = s["batch"]
    patterns = []
    for _ in range(steps):
        torch.randint(len(bank["splits"]["train"]), (batch,), generator=draw)
        torch.randint(len(bank["splits"]["discovery"]), (batch, 2), generator=draw)
        patterns.append(masks(cfg, batch, rng, mode=s["mode"]))
    if last is not None:
        require(torch.equal(last["masks"], rng.get_state()), "Mask RNG mismatch")
        require(torch.equal(last["draw"], draw.get_state()), "Occurrence RNG mismatch")
    h = torch.cat(patterns)
    x, y = h.split([cfg.inputs, cfg.outputs], dim=1)
    if s["mode"] in ("mixed", "scoring"):
        for part in (x, y):
            starts = part[:, 0].long() + (part[:, 1:] & ~part[:, :-1]).sum(1)
            require((starts <= 1).all(), "Discontinuous mask")
    require(h.any(1).all(), "Empty mask")
    forward = x.all(1) & y.any(1) & (y[:, 1:] >= y[:, :-1]).all(1)
    if s["mode"] == "scoring":
        require(forward.all(), "Control received non-scoring mask")
    return dict(
        sampler_step=steps,
        checked_rng=last is not None,
        next_output_share=float((forward.double() / h.sum(1)).mean()),
        visible_native_prefix=float((~h[:, 0]).double().mean()),
    )


def check_counts(bank, panel, split):
    n = bank["meta"]["n"]
    counts = {}
    for group in (split, "train"):
        outputs = bank["tokens"][bank["splits"][group][:, 1], n : n + 3].tolist()
        counts[group] = Counter(tuple(row[:k]) for row in outputs for k in range(1, 4))
    require(panel["draws"] == len(bank["splits"][split]), "Draw count mismatch")
    events = panel["events"]
    require(len(events) == len(counts[split]), "Event count mismatch")
    require({tuple(e) for e, _, _ in events} == set(counts[split]), "Wrong events")
    for e, observed, train in events:
        require(
            observed == counts[split][tuple(e)] and train == counts["train"][tuple(e)],
            "Event frequency mismatch",
        )
    return len(events)


@torch.inference_mode()
def check_rates(model, bank, panel, split, step):
    """Rebuild event counts and score every displayed prefix with the public scorer."""
    check_counts(bank, panel, split)
    events = panel["events"]
    # Score the longest prefixes once and recover their shorter prefixes by truncation.
    paths = torch.tensor([e for e, _, _ in events if len(e) == 3])
    values = torch.cat([model.log_rates(batch) for batch in paths.split(32)])
    lookup = {
        tuple(e[:k]): row[k - 1]
        for e, row in zip(paths.tolist(), values, strict=True)
        for k in range(1, 4)
    }
    actual = torch.stack([lookup[tuple(e)] for e, _, _ in events])
    expected = torch.tensor(panel["scores"][str(step)], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=5e-5)
    return dict(
        events=len(events), max_abs_log_error=float((actual - expected).abs().max())
    )


def audit_run(folder, bank):
    if not (folder / "best.pt").exists():
        # The width ablation streams rates before it transfers the checkpoint.
        result = {"unverified_model": "No local best.pt"}
        path = folder / "dashboard_rates.json"
        if path.exists():
            rates = json.loads(path.read_text())
            for split in ("dev", "test"):
                result[split + "_counts"] = check_counts(bank, rates[split], split)
        return result
    saved = load(folder / "best.pt")
    model = Estimator.restore(saved)
    cfg, s = model.cfg, saved["settings"]
    step = saved["step"]
    settings = json.loads((folder / "settings.json").read_text())
    check_bank(bank, saved)
    # Torch preserves a tuple for the prompt. JSON serializes it as a list.
    require(
        json.loads(json.dumps(saved["meta"])) == settings["meta"], "Metadata mismatch"
    )
    current = settings["settings"]
    if s != current:
        require(
            "resumed_from" in current
            and step <= current.get("inherited_through", s["steps"]) < current["steps"]
            and fit_settings(s) == fit_settings(current),
            "Settings mismatch",
        )
    require(cfg.mirror_native == s.get("mirror_native", False), "Native path mismatch")
    require(
        cfg.normalize_exchange == s.get("normalize_exchange", False),
        "Exchange normalization mismatch",
    )
    require(
        (cfg.inputs, cfg.outputs, cfg.vocab)
        == tuple(bank["meta"][k] for k in ("n", "m", "vocab")),
        "Token dimensions differ",
    )
    require(
        (cfg.width, cfg.heads, cfg.depth, cfg.read_native)
        == (s.get("width", 64), 4, s["depth"], s["native"]),
        "Architecture mismatch",
    )
    require(
        sum(p.numel() for p in model.parameters()) == s["parameters"],
        "Parameter mismatch",
    )
    log = [
        json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()
    ]
    best = min(log, key=lambda r: r["dev_output_nats"])
    require(step == best["step"], "Checkpoint differs from dev minimum")
    dev = validation(model, bank, bank["splits"]["dev"][:, 1])
    require(abs(dev - best["dev_output_nats"]) < 1e-5, "Dev loss mismatch")
    result = dict(
        step=step,
        width=cfg.width,
        mirror_native=cfg.mirror_native,
        dev_nll=dev,
        probes=check_graph(model, bank),
        **check_sampler(folder, saved, cfg, bank),
    )
    # The trainer writes best.pt and the log before publishing the live panels.
    path = folder / "dashboard_rates.json"
    rates = json.loads(path.read_text()) if path.exists() else {}
    latest = max(map(int, rates.get("test", {}).get("scores", {})), default=0)
    if latest < step:
        result["unverified_panel"] = (
            f"Latest published step {latest} predates best {step}"
        )
    else:
        require(step == rates["best"], "Dashboard selected a different step")
        for split in ("dev", "test"):
            result[split] = check_rates(model, bank, rates[split], split, step)
    return result


def prompt_panels(panel, prompts, steps, split, banks=None):
    """Undo the dashboard concatenation, retaining each prompt's denominator."""
    lengths = panel["lengths"]
    require(set(lengths) == set(prompts), "Prompt set mismatch")
    require(sum(lengths.values()) == panel["draws"], "Pooled denominator mismatch")
    parts = {p: dict(events=[], scores={}, draws=lengths[p]) for p in prompts}
    for event, seen, train, pid, total in panel["events"]:
        require(pid in parts and total == lengths[pid], "Prompt denominator mismatch")
        parts[pid]["events"].append([event, seen, train])
    require(set(panel["scores"]) == set(map(str, steps)), "Panel steps disagree")
    for step, values in panel["scores"].items():
        require(len(values) == len(panel["events"]), "Missing event scores")
        for part in parts.values():
            part["scores"][step] = []
        for row, lp in zip(panel["events"], values, strict=True):
            require(math.isfinite(lp) and lp <= 0, "Invalid log probability")
            parts[row[3]]["scores"][step].append(lp)
    for pid, part in parts.items():
        events = part["events"]
        counts = {tuple(e): seen for e, seen, _ in events}
        require(len(events) == len(counts), "Duplicate prompt event")
        totals = Counter()
        for e, seen in counts.items():
            require(1 <= len(e) <= 3 and seen > 0, "Invalid event")
            totals[e[:-1]] += seen
        require(totals.pop((), 0) == part["draws"] > 0, "Wrong first-token counts")
        require(
            totals == {e: c for e, c in counts.items() if len(e) < 3},
            "Inconsistent prefix counts",
        )
        if banks is not None:
            check_counts(banks[pid], part, split)
        for values in part["scores"].values():
            scores = dict(zip(counts, values, strict=True))
            require(
                all(lp <= scores.get(e[:-1], 0) for e, lp in scores.items()),
                "Increasing prefix probability",
            )
    return parts


def audit_shared(folder, info, source=None):
    from .multiprompt import PromptEstimator, checked_material, corpus

    prompts = info["settings"]["prompts"]
    require(len(set(prompts)) == len(prompts) > 0, "Invalid prompt list")
    result = dict(prompts=len(prompts), checked_source=source is not None)
    banks = None
    if source is not None:
        checked_material(source, prompts)
        banks = {p: corpus(source, p) for p in prompts}
        totals = {s: sum(len(b["splits"][s]) for b in banks.values()) for s in SPLITS}
        require(totals == info["meta"]["counts"], "Wrong source counts")
    rates_path = folder / "dashboard_rates.json"
    if not rates_path.exists():
        return dict(result, unverified_panel="No published rates yet")
    rates = json.loads(rates_path.read_text())
    steps = sorted(map(int, rates["dev"]["scores"]))
    log = [
        json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()
    ]
    # The relay publishes the log first. Compare only complete snapshots.
    require(
        steps and [r["step"] for r in log[: len(steps)]] == steps, "Missing history"
    )
    for r in log[: len(steps)]:
        dev = r["dev_by_prompt"]
        require(set(dev) == set(prompts), "Missing prompt dev loss")
        require(
            math.isclose(
                sum(dev.values()) / len(dev), r["dev_output_nats"], abs_tol=1e-10
            ),
            "Dev mean mismatch",
        )
    best = min(log[: len(steps)], key=lambda r: r["dev_output_nats"])
    require(best["step"] == rates["best"], "Wrong shared dev checkpoint")
    result.update(step=best["step"], latest=steps[-1], snapshots=len(steps))
    panels = {}
    for split in ("dev", "test"):
        panel = rates[split]
        require(
            info["meta"]["counts"][split] == panel["draws"], "Incorrect split total"
        )
        panels[split] = prompt_panels(panel, prompts, steps, split, banks)
        result[split + "_events"] = len(panel["events"])
    if not (folder / "best.pt").exists() or banks is None:
        return dict(
            result,
            unverified_model="Need local best.pt and --source to recompute logits",
        )
    saved = load(folder / "best.pt")
    require(
        list(saved["prompts"]) == prompts and saved["settings"] == info["settings"],
        "Wrong shared checkpoint",
    )
    require(saved["step"] == best["step"], "Wrong checkpoint step")
    model = PromptEstimator.from_snapshot(saved, prompts[0])
    for i, pid in enumerate(prompts):
        model.active = i
        bank = banks[pid]
        dev = validation(model, bank, bank["splits"]["dev"][:, 1])
        require(
            abs(dev - best["dev_by_prompt"][pid]) < 1e-5, "Prompt dev loss mismatch"
        )
        for split in panels:
            check_rates(model, bank, panels[split][pid], split, best["step"])
    return dict(result, checked_model=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    root = args.root
    torch.set_num_threads(1)
    for path in sorted(root.rglob("settings.json")):
        folder = path.parent
        print(folder.relative_to(root), flush=True)
        info = json.loads(path.read_text())
        if "prompts" in info["settings"]:
            result = audit_shared(folder, info, args.source)
        else:
            result = audit_run(folder, load_bank(folder.parent / "bank.pt"))
        print(json.dumps(result), flush=True)
