"""Matched, history-only estimators over persistent Pile generation shards."""

from dataclasses import asdict
import json
import math
import time

import numpy as np
import torch
from torch import nn
from experiments.rare_arc.qwen import native
from .greedy_fit import CFG, GreedyEstimator, ce, log_rates
from .qwen_grid import Tower, SEED
from .temperature_bank import PEAK
from .temperature_fit import ARMS, table
from .large_data import N_TRAIN, N_TEST, TEST_PER, TRAIN_PER

CHECK = 256
PATIENCE = 10
EPOCH = N_TRAIN * TRAIN_PER // 2
LIMIT = 2 * EPOCH


def read(p):
    return json.loads(p.read_text())


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def history(bank, device):
    d = load(bank / "subject_history.pt")
    assert native.safe(d["text"]).all() and d["features"].isfinite().all()
    assert torch.equal(d["steps"], torch.arange(1, 257))
    return tuple(x.to(device) for x in (d["steps"] * 8, d["text"], d["features"]))


def checked(bank, info, key):
    path = bank / (key + ".pt")
    if native.sha(path) != info["outputs"][key]["sha256"]:
        raise ValueError("Checksum mismatch " + key)
    x = load(path)
    if (
        not native.safe(x[..., :8]).all()
        or not native.safe(torch.cat([x[..., :8], x[..., 10:15]], -1)).all()
    ):
        raise ValueError("Unsafe path")
    if (
        x.size(-1) == 20
        and not native.safe(torch.cat([x[..., :8], x[..., 15:20]], -1)).all()
    ):
        raise ValueError("Unsafe paired path")
    return x


def learn(bank, out, arm, commit):
    if arm not in ARMS:
        raise ValueError(arm)
    start = time.monotonic()
    meta = read(bank / "manifest.json")
    assert len(meta["outputs"]) == N_TRAIN + N_TEST
    data = torch.cat(
        [checked(bank, meta, f"train_{i:02}") for i in range(N_TRAIN)], dim=1
    )
    assert data.shape == (257, 16384, 20) and torch.equal(
        data[192:, :, 10:15], data[192:, :, 15:]
    )
    target = slice(10, 15) if arm == "greedy" else slice(15, 20)
    train_y = data[:256, :, target].long().cuda()
    val = data[256, :, 10:15].long()
    tokens, counts = val.unique(dim=0, return_counts=True)
    val_y = tokens.cuda()
    val_t = torch.full((len(tokens),), 256, device="cuda")
    counts = counts.cuda()
    h = history(bank, "cuda")
    w = table().cuda()
    torch.manual_seed(SEED + 7)
    net = GreedyEstimator(w, CFG, Tower(lr=PEAK)).cuda()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0006, betas=(0.9, 0.98), weight_decay=0.02, fused=True
    )
    gen = torch.Generator(device="cuda").manual_seed(SEED + 33)
    grid = torch.arange(256, device="cuda").repeat_interleave(2)
    best = anchor = float("inf")
    stale = 0
    total = 0
    rows = []
    opts = dict(
        bank=bank.name,
        arm=arm,
        tower=asdict(net.subject),
        model=asdict(net.config),
        query_activations=False,
        seed=SEED + 7,
        sampler_seed=SEED + 33,
        patience=PATIENCE,
        min_delta=0.002,
        epoch=EPOCH,
        check=CHECK,
        cap=LIMIT,
        clock_scale=8,
    )
    start_step = 0
    if out.name.endswith("_continued"):
        parent = bank.parent / (bank.name + "_fit")
        prev = load(parent / (arm + ".pt"))
        assert (
            prev["step"] == LIMIT and prev["arm"] == arm and prev["bank"] == bank.name
        )
        net.load_state_dict(prev["weights"], strict=True)
        start_step = best_step = prev["step"]
        best = anchor = prev["validation_ce"]
        rows = read(parent / (arm + "_progress.json"))["rows"]
        assert rows[-1]["step"] == start_step
        # The archived run contains model weights only. Warm-restart AdamW and
        # advance the sampling RNG past the two completed permutations.
        for _ in range(2):
            torch.rand((256, EPOCH * 2), device="cuda", generator=gen)
        opts.update(parent=parent.name, optimizer_restart=True, cap=LIMIT + 2 * EPOCH)
        native.save(out / (arm + ".pt"), prev)
    for step in range(start_step + 1, opts["cap"] + 1):
        net.train()
        if (step - 1) % EPOCH == 0:
            order = torch.rand((256, EPOCH * 2), device="cuda", generator=gen).argsort(
                1
            )
        j = ((step - 1) % EPOCH) * 2
        y = train_y[grid, order[:, j : j + 2].reshape(-1)]
        lr = (
            0.0006
            * min(step / 128, 1.0)
            * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(step / EPOCH, 1.0))))
        )
        if start_step:
            elapsed = step - start_step
            lr = min(1.0, elapsed / 128) * (
                1e-6 + 7e-6 * (1 + math.cos(math.pi * min(elapsed / 4096, 1.0)))
            )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ce(net, net.memory(h), grid, y)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total += loss.item()
        if step % CHECK:
            continue
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lp = log_rates(net, net.memory(h), val_t, val_y)
            v = -(counts.double() * lp).sum().item() / (len(val) * 5)
        if not math.isfinite(v):
            raise ArithmeticError("Invalid CE")
        rows.append(dict(step=step, train=total / CHECK, val=v, lr=lr))
        total = 0
        if v < best:
            best, best_step = v, step
            native.save(
                out / (arm + ".pt"),
                dict(weights=net.state_dict(), step=step, validation_ce=v, **opts),
            )
        if v < anchor - 0.002:
            anchor, stale = v, 0
        else:
            stale += 1
        stage = "Training"
        if step >= EPOCH and stale >= PATIENCE:
            stage = "Validation plateau"
        elif step == opts["cap"]:
            stage = "Update cap"
        native.save(
            out / (arm + "_live.pt"),
            dict(y=tokens, count=counts.cpu(), lp=lp.cpu(), step=step),
        )
        status = dict(
            stage=stage,
            step=step,
            best=best,
            best_step=best_step,
            rows=rows,
            stale=stale,
            seconds=round(time.monotonic() - start, 1),
        )
        native.write(out / (arm + "_progress.json"), status)
        print(arm, stage, rows[-1], stale, status["seconds"], flush=True)
        commit()
        if stage != "Training":
            break
    return dict(
        arm=arm,
        stage=stage,
        step=step,
        best=best,
        best_step=best_step,
        seconds=status["seconds"],
        sha256=native.sha(out / (arm + ".pt")),
    )


@torch.no_grad()
def score_partition(bank, out, index, commit):
    """Score both models on all evaluation rows. Each worker handles one shard."""
    start = time.monotonic()
    key = f"eval_{index:02}"
    data = checked(bank, read(bank / "manifest.json"), key)
    y = data[:, 10:15].long().cuda()
    assert y.shape == (TEST_PER, 5)
    h = history(bank, "cuda")
    net = GreedyEstimator(table().cuda(), CFG, Tower(lr=PEAK)).cuda()
    grid = torch.full((len(y),), 256, device="cuda")
    results = []
    for arm in ARMS:
        weights = load(out / (arm + ".pt"))
        net.load_state_dict(weights["weights"], strict=True)
        net.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            memory = net.memory(h)
            pieces = [
                log_rates(net, memory, g, q)
                for g, q in zip(grid.split(50000), y.split(50000))
            ]
        results.append(torch.cat(pieces).cpu())
    score = torch.stack(results, 1)
    assert torch.isfinite(score).all() and (score <= 1e-5).all()
    dest = out / (key + "_logp.pt")
    native.save(dest, score)
    commit()
    return dict(key=key, sha256=native.sha(dest), seconds=time.monotonic() - start)


def bins(p, q):
    levels = np.floor(np.log10(p)).astype(int)
    result = {}
    for group, filter_ in [
        ("all", np.ones(len(q), bool)),
        ("one", q == 1 / 10_000_000),
        ("many", q > 1 / 10_000_000),
    ]:
        k = levels[filter_]
        if not len(k):
            result[group] = []
            continue
        start = k.min()
        count = np.bincount(k - start)
        a = np.bincount(k - start, weights=p[filter_])
        b = np.bincount(k - start, weights=q[filter_])
        result[group] = [
            dict(
                d=int(i + start), p=a[i] / count[i], q=b[i] / count[i], n=int(count[i])
            )
            for i in np.flatnonzero(count)
        ]
    return result


def aggregate(bank, out, score_info, training, commit):
    meta = read(bank / "manifest.json")
    ys = []
    pred = []
    for rec in sorted(score_info, key=lambda r: r["key"]):
        x = checked(bank, meta, rec["key"])
        ys.append(x[:, 10:15].contiguous())
        file = out / (rec["key"] + "_logp.pt")
        if native.sha(file) != rec["sha256"]:
            raise ValueError("Prediction hash mismatch")
        pred.append(load(file))
    y = torch.cat(ys).numpy()
    lp = torch.cat(pred).double().numpy()
    n = len(y)
    assert n == 10_000_000 and len(lp) == n
    # Group exact 20-byte token tuples. Use one prediction per distinct event.
    codes = y.view("V20").reshape(-1)
    _, idx, cnt = np.unique(codes, return_index=True, return_counts=True)
    truth = cnt.astype(np.float64) / n
    assert cnt.sum() == n
    result = dict(
        reason="Validation plateau"
        if all(r["stage"] == "Validation plateau" for r in training)
        else "Update cap",
        training=training,
        unique=len(cnt),
        n=n,
        best_step={r["arm"]: r["best_step"] for r in training},
        evaluation_shards=score_info,
    )
    full = {}
    for j, arm in enumerate(ARMS):
        logq = lp[idx, j]
        q = np.exp(logq)
        error = np.abs(np.log(truth) - logq)
        tv = float(1 - np.minimum(q, truth).sum())
        kl = float((truth * (np.log(truth) - logq)).sum())
        mass = float(q.sum())
        detail = {}
        for lo, hi in [(1, 1), (2, 9), (10, 99), (100, 999), (1000, n)]:
            use = (cnt >= lo) & (cnt <= hi)
            if use.any():
                detail[str(lo)] = dict(
                    n=int(use.sum()),
                    within_two=float((error[use] <= math.log(2)).mean()),
                    median_factor=float(np.exp(np.median(error[use]))),
                )
        final = dict(
            tv=tv,
            mass=mass,
            kl=kl,
            within_two=float((error <= math.log(2)).mean()),
            median_factor=float(np.exp(np.median(error))),
            by_count=detail,
        )
        result[arm] = dict(ce=float(-(truth * logq).sum() / 5), tv=tv, final=final)
        full[arm] = dict(tv=tv, mass=mass, bins=bins(q, truth))
    sample = np.random.default_rng(777).choice(
        len(idx), min(len(idx), 30000), replace=False
    )
    points = [
        [y[idx[i]].tolist(), int(cnt[i]), *(lp[idx[i]] / math.log(10)).tolist()]
        for i in sample
    ]
    native.write(
        out / "calibration.json",
        dict(
            arms=ARMS,
            denominator=n,
            kind="test",
            steps={"256": points},
            full=full,
            updates=result["best_step"],
        ),
    )
    native.write(out / "metrics.json", result)
    native.save(
        out / "event_rates.pt",
        dict(
            tokens=torch.from_numpy(y[idx]),
            counts=torch.from_numpy(cnt.astype(np.int32)),
            log_rates=torch.from_numpy(lp[idx].astype(np.float32)),
            arms=list(ARMS),
            denominator=n,
        ),
    )
    commit()
    return {a: result[a] for a in ARMS}


def restore(folder, arm, directory=native.SOURCE, device="cpu"):
    """Load a large-run estimator locally or from its mounted volume folder."""
    from pathlib import Path
    from .model import Config

    if arm not in ARMS:
        raise ValueError(arm)
    folder = Path(folder)
    snapshot = load(folder / (arm + ".pt"))
    if snapshot["query_activations"] or snapshot["arm"] != arm:
        raise ValueError("Wrong snapshot")
    net = GreedyEstimator(
        table(directory), Config(**snapshot["model"]), Tower(**snapshot["tower"])
    )
    net.load_state_dict(snapshot["weights"], strict=True)
    return net.to(device).eval(), history(folder.parent / snapshot["bank"], device)
