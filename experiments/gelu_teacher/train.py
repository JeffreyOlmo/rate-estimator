"""Paired GELU-1L one-step versus hybrid training. All model work runs on Modal."""

import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch

from .data import DEV, ROWS, prepare, states
from .model import Interpreter

ARMS = ("teacher", "hybrid")
SEED = 6157
BATCH = 64
LR = 0.0003


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


def schedule(steps):
    """Match prompt, teacher cut and batch seeds. Only the hybrid changes source."""
    r = random.Random(SEED)
    short, long = round(steps * .09), round(steps * .01)
    depths = [1] * (steps - short - long) + [r.randint(2, 4) for _ in range(short)] + [32] * long
    r.shuffle(depths)
    return depths


@torch.no_grad()
def batch(subject, bank, step, depth, cut):
    g = torch.Generator(device="cuda").manual_seed(SEED * 100000 + step)
    def draw(n, size):
        return torch.randint(n, size, generator=g, device="cuda")

    if depth == 1:
        pool = bank["eligible"][cut - 1]
        row = pool[draw(len(pool), (BATCH,))]
        prefix = bank["x"][row, :cut]
        winner = bank["teachers"][row, cut - 1, None]
        ids = torch.cat((prefix, winner), 1)
        tape = bank["tape"][row, :cut]
    else:
        row = draw(ROWS, (BATCH,))
        ids = torch.cat((bank["x"][row], bank["y"][row, :depth]), 1)
        tape = states(subject, ids[:, :-1]).half()
    disc = bank["discovery"]
    histories = disc[draw(len(disc), (BATCH, 2)), :ids.size(1) - 1]
    return ids, tape, histories


def make_panels(banks, split):
    """Each point retains its law. Counts never combine events from different laws."""
    events, groups = [], []
    for law, b in enumerate(banks):
        y = b[split][:, :3]
        for j in range(3):
            counts = Counter(map(tuple, b["y"][:, :j + 1].tolist()))
            keys, group, totals = torch.unique(y[:, :j + 1], dim=0,
                                                return_inverse=True, return_counts=True)
            idx = torch.zeros(len(keys), dtype=torch.long, device=y.device)
            idx.scatter_(0, group, torch.arange(len(y), device=y.device))
            groups.append((law, j, idx))
            events.extend([v, c, counts[tuple(v)], b["name"]] for v, c in
                          zip(keys.tolist(), totals.tolist(), strict=True))
    draws = [len(b[split]) for b in banks]
    if len(set(draws)) != 1:
        raise ValueError("The panel needs a common per-law denominator")
    return dict(events=events, draws=draws[0], scores={}), groups


@torch.no_grad()
def panel_scores(model, banks, split, groups):
    logq = [model.score(i, b["n"], b[split][:, :3]) for i, b in enumerate(banks)]
    values = torch.cat([logq[i][index, j] for i, j, index in groups])
    loss = float(-torch.stack([lp[:, -1].mean() for lp in logq]).mean() / 3)
    if not math.isfinite(loss) or not values.isfinite().all():
        raise ValueError("Nonfinite event score")
    return loss, [round(x, 6) for x in values.tolist()]


def stats(paths):
    return {str(k): float(-paths[:, k - 1].mean() / k) for k in (1, 2, 3, 4, 8, 16, 32)}


@torch.no_grad()
def final(model, banks, folder, best):
    snap = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(snap["model"])
    model.eval()
    scores, by_law, tail = [], {}, {}
    for i, b in enumerate(banks):
        path = model.score(i, b["n"], b["test"]).cpu()
        if not path.isfinite().all():
            raise ValueError("Nonfinite sequence probability")
        by_law[b["name"]] = stats(path)
        scores.append(path)
        for k in (1, 2, 3):
            train = set(map(tuple, b["y"][:, :k].tolist()))
            observed = Counter(map(tuple, b["test"][:, :k].tolist()))
            pred = dict(zip(map(tuple, b["test"][:, :k].tolist()), path[:, k-1].tolist()))
            m = tail.setdefault(str(k), dict(events=0, within2=0, absent=0,
                                           absent_within2=0, frequent=0, frequent_within2=0))
            for e, hits in observed.items():
                ok = int(abs(pred[e] - math.log(hits / len(path))) <= math.log(2))
                m["events"] += 1
                m["within2"] += ok
                if e not in train:
                    m["absent"] += 1
                    m["absent_within2"] += ok
                if hits >= 5:
                    m["frequent"] += 1
                    m["frequent_within2"] += ok
    scores = torch.cat(scores)
    summary = dict(checkpoint_step=best, heldout_nats=stats(scores), by_law=by_law,
                   prefix_calibration=tail, test_draws=len(scores))
    save(folder / "paths.pt", scores)
    save(folder / "metrics.json", summary)
    return summary, scores


def validate_graph(model, subject, b):
    """Guard against leakage, and verify that every conditional read uses its real prefix."""
    with torch.no_grad():
        ids = torch.cat((b["x"][:4], b["teachers"][:4, -1:]), 1)
        tape = b["tape"][:4]
        hidden = torch.zeros_like(ids, dtype=torch.bool)
        hidden[:, 2::3] = True
        hidden[:, -1] = True
        ref = model(ids, hidden, 0, tape)
        poisoned = tape.clone()
        poisoned[:, 2:] = torch.nan
        torch.testing.assert_close(model(ids.masked_fill(hidden, -1), hidden, 0, poisoned), ref)
        out = b["test"][:4, :3]
        path = model.score(0, b["n"], out)
        torch.testing.assert_close(model.score(0, b["n"], out[:, :1]), path[:, :1])
        assert torch.isfinite(path).all()


def run(folder, steps, commit):
    start = time.monotonic()
    torch.manual_seed(SEED)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    def report(item):
        records.append(item)
        print(item, flush=True)
    subject, banks = prepare(report)
    torch.set_num_threads(3)
    device = subject.embed.W_E.device
    vocab, width = subject.embed.W_E.shape
    spec = dict(vocab=vocab, native_width=width,
                max_context=max(b["n"] for b in banks) + 31, laws=len(banks))
    torch.manual_seed(SEED)
    base = Interpreter(**spec).to(device)
    validate_graph(base, subject, banks[0])
    models = {name: copy.deepcopy(base) for name in ARMS}
    optimizers = {arm: torch.optim.AdamW(m.parameters(), lr=LR, fused=True)
                  for arm, m in models.items()}
    depths = schedule(steps)
    r = random.Random(SEED + 3)
    best = {a: float("inf") for a in ARMS}
    series = {a: [] for a in ARMS}
    losses = {a: [] for a in ARMS}
    norms = {a: [] for a in ARMS}
    panels = {split: make_panels(banks, split) for split in ("dev", "test")}
    rates = {a: dict(snapshots=True, **{s: copy.deepcopy(panel[0]) for s, panel in panels.items()})
             for a in ARMS}
    save(folder / "audit.json", records)
    for arm in ARMS:
        root = folder / arm
        root.mkdir()
        meta = dict(prompt_id="ARC · 8 laws", n="21–34", m=32,
                    counts=dict(train=ROWS * 8, dev=DEV * 8,
                                discovery=sum(len(b["discovery"]) for b in banks),
                                test=sum(len(b["test"]) for b in banks)))
        cfg = dict(steps=steps, seed=SEED, task="gelu_teacher", subject="GELU-1L",
                   width=64, depth=1, native=True, mirror_native=True, batch=BATCH,
                   mode="permutation", lr=LR, warmup=128,
                   arm=arm, lengths={b["name"]: b["n"] for b in banks},
                   source_counts=dict(Counter(depths if arm == "hybrid" else [1] * steps)),
                   parameters=sum(p.numel() for p in base.parameters() if p.requires_grad))
        save(root / "settings.json", dict(settings=cfg, meta=meta))
        yield arm, "setup", cfg, meta, {s: (v[0]["events"], v[0]["draws"]) for s, v in panels.items()}
    commit()
    for step, depth in enumerate(depths, 1):
        law = r.randrange(len(banks))
        b = banks[law]
        cut = r.randint(1, b["n"])
        teacher = batch(subject, b, step, 1, cut)
        for arm, model in models.items():
            model.train()
            args = teacher if arm == "teacher" or depth == 1 else batch(subject, b, step, depth, cut)
            x, tape, histories = args
            opt = optimizers[arm]
            opt.param_groups[0]["lr"] = LR * min(step / 128, 1.)
            opt.zero_grad(set_to_none=True)
            gen = torch.Generator().manual_seed(SEED * 1000000 + step)
            loss = model.objective(x, law, tape, histories, gen)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses[arm].append(loss.detach())
            norms[arm].append(grad)
        if step == 1 or step == 128 or step % 512 == 0 or step == steps:
            for arm, model in models.items():
                root = folder / arm
                model.eval()
                dev, dl = panel_scores(model, banks, "dev", panels["dev"][1])
                test, tl = panel_scores(model, banks, "test", panels["test"][1])
                record = dict(step=step, dev_output_nats=dev, test_output_nats=test,
                              train_nats=float(torch.stack(losses[arm]).mean()),
                              max_grad_norm=float(torch.stack(norms[arm]).max()),
                              seconds=round(time.monotonic() - start, 2))
                losses[arm].clear()
                norms[arm].clear()
                if dev < best[arm]:
                    best[arm] = dev
                    rates[arm]["best"] = step
                    save(root / "best.pt", dict(step=step, model=model.state_dict(), spec=spec))
                series[arm].append(record)
                rates[arm]["dev"]["scores"][str(step)] = dl
                rates[arm]["test"]["scores"][str(step)] = tl
                with (root / "history.jsonl").open("a") as f:
                    f.write(json.dumps(record, allow_nan=False) + "\n")
                save(root / "dashboard_rates.json", rates[arm])
                save(root / "last.pt", dict(step=step, model=model.state_dict(), spec=spec,
                     optimizer=optimizers[arm].state_dict(), sampler=r.getstate(), seed=SEED,
                     schedule=depths, planned_steps=steps, history=series[arm]))
                print(arm, record, flush=True)
                yield arm, "progress", record, rates[arm]["best"], dl, tl
            commit()
    paths = {}
    for arm, model in models.items():
        result, paths[arm] = final(model, banks, folder / arm, rates[arm]["best"])
        commit()
        yield arm, "result", result
    comparison = {}
    for k in (1, 2, 3, 4, 8, 16, 32):
        d = (paths["teacher"][:, k-1] - paths["hybrid"][:, k-1]) / k
        # Mean over fixed laws, uncertainty from independent within-law test draws.
        se = float((d.reshape(8, -1).var(dim=1).mean() / len(d)).sqrt())
        comparison[str(k)] = dict(hybrid_minus_teacher=float(d.mean()), paired_se=se)
    save(folder / "comparison.json", comparison)
    commit()
    yield "paired", "comparison", comparison
