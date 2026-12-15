"""Evaluate a stochastic 48-token continuation and the joint 50-token trajectory."""

from collections import Counter
import json

import torch


@torch.inference_mode()
def validation_panel(model, rows, batch=32):
    """Stratify two dev factors per trajectory across all continuation positions."""
    device = next(model.parameters()).device
    n, m = model.cfg.inputs, model.cfg.outputs
    if m % 2:
        raise ValueError("Expected an even output horizon")
    # The rows were randomly ordered before splitting. Each pair of sampled
    # positions is 24 steps apart. Average by position to avoid frequency drift.
    index = torch.arange(len(rows) * 2)
    row = index % len(rows)
    t = (row + (index // len(rows)) * (m // 2)) % m
    lp = []
    for ix in index.split(batch):
        ids = rows[row[ix]].to(device)
        pos = torch.arange(n + m, device=device)
        j = t[ix].to(device) + n
        hidden = (pos < n) | (pos >= j[:, None])
        h = model(ids, hidden)
        pick = (torch.arange(len(ids), device=device), j)
        lp.append(model.head.logp(h[pick], ids[pick]).double().cpu())
    logp = torch.cat(lp)
    counts = t.bincount(minlength=m)
    if (counts == 0).any():
        raise ValueError("Development panel does not cover every position")
    return float(-(logp / counts[t]).sum() / m)


@torch.inference_mode()
def direct(model, outputs, batch=32):
    """Exactly one law-only query for each distinct visible prefix."""
    device = next(model.parameters()).device
    n, m = model.cfg.inputs, model.cfg.outputs
    if not (1 <= outputs.size(1) <= m):
        raise ValueError("Out of range")
    logp = torch.empty(outputs.shape, dtype=torch.float64)
    for j, y in enumerate(outputs.T):
        if j == 0:
            unique = outputs[:1, :0]
            inverse = torch.zeros(len(outputs), dtype=torch.long)
        else:
            unique, inverse = torch.unique(outputs[:, :j], dim=0, return_inverse=True)
        pieces = []
        for visible in unique.split(batch):
            ids = torch.zeros(len(visible), n + m, device=device, dtype=torch.long)
            ids[:, n : n + j] = visible.to(device)
            hidden = torch.ones_like(ids, dtype=torch.bool)
            hidden[:, n : n + j] = False
            pieces.append(model(ids, hidden)[:, n + j].cpu())
        state = torch.cat(pieces)[inverse]
        for ix in torch.arange(len(outputs)).split(512):
            logp[ix, j] = (
                model.head.logp(state[ix].to(device), y[ix].to(device)).double().cpu()
            )
        if (j + 1) % 8 == 0:
            print(f"Scored through continuation token {j+1}/{m}", flush=True)
    return logp.cumsum(1)


@torch.inference_mode()
def joint_factors(model, rows):
    """The first n token factors q(x_i | y, x_<i) with no native or peer context."""
    n = model.cfg.inputs
    terms = []
    for t in range(n):
        hidden = torch.zeros_like(rows, dtype=torch.bool)
        hidden[:, t:n] = True
        h = model(rows, hidden)
        terms.append(model.head.logp(h[:, t], rows[:, t]).double())
    return torch.stack(terms, 1)


def live_panel(model, bank, split, *, through=3):
    """Keep the original three lengths separate so old score vectors stay valid."""
    n = model.cfg.inputs
    through = min(through, model.cfg.outputs)
    tokens = bank["tokens"]
    train = tokens[bank["splits"]["train"][:, 1], n : n + through]
    test = tokens[bank["splits"][split][:, 1], n : n + through]
    y, count = test.unique(dim=0, return_counts=True)
    scores = direct(model, y)
    entries, values = [], []
    for k in range(1, through + 1):
        hits = Counter(map(tuple, train[:, :k].tolist()))
        seen = {}
        for i, event in enumerate(y[:, :k].tolist()):
            key = tuple(event)
            if key not in seen:
                seen[key] = len(entries)
                entries.append([event, 0, hits[key]])
                values.append(float(scores[i, k - 1]))
            entries[seen[key]][1] += int(count[i])
        if k == min(3, through):
            cut = len(entries)
    panel = dict(draws=len(test), events=entries[:cut])
    if len(entries) > cut:
        panel["extended"] = dict(events=entries[cut:], values=values[cut:])
    return panel, values[:cut]


def record_extended(panel, step, events, values):
    if not events:
        return
    extra = panel.setdefault("extended", dict(events=events, scores={}))
    if extra["events"] != events or len(events) != len(values):
        raise ValueError("Extended calibration panel changed")
    extra["scores"][str(step)] = [round(v, 6) for v in values]


def publish(model, bank, folder, step, best):
    dest = folder / "dashboard_rates.json"
    result = json.loads(dest.read_text()) if dest.exists() else {}
    for split in ("dev", "test"):
        panel, values = live_panel(model, bank, split, through=6)
        extra = panel.pop("extended", None)
        if split not in result:
            result[split] = dict(**panel, scores={})
        if panel["events"] != result[split]["events"]:
            raise ValueError("Live score panel changed")
        result[split]["scores"][str(step)] = values
        if extra:
            record_extended(result[split], step, **extra)
    result.update(best=best, snapshots=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    tmp.replace(dest)
