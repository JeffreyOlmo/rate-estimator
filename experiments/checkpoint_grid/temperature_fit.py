"""Two synchronized learners on one pretrained Qwen trajectory."""

from dataclasses import asdict
from pathlib import Path
import time
import json
import math
import torch
from torch import nn

from experiments.rare_arc.qwen import native
from .greedy_fit import (
    CFG,
    GreedyEstimator,
    ce,
    log_rates,
    splits,
    evaluate,
    CHECK,
    PATIENCE,
    MIN_DELTA,
    CAP,
)
from .qwen_grid import SEED, Tower
from .model import Config
from .temperature_bank import COLD, STEPS, PEAK

ARMS = ("greedy", "annealed")


def table(directory=native.SOURCE):
    from safetensors import safe_open

    shard = Path(directory) / native.SHARD
    if (
        native.sha(shard)
        != json.loads(native.INPUTS.read_text())["qwen/" + native.SHARD]
    ):
        raise ValueError("Pretrained checkpoint mismatch")
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor("model.language_model.embed_tokens.weight").float()


def load_history(bank, device):
    h = torch.load(Path(bank) / "history.pt", map_location="cpu", weights_only=True)
    assert native.safe(h["text"]).all() and h["features"].isfinite().all()
    assert torch.equal(h["steps"], torch.arange(1, STEPS + 1))
    # Use the original estimator's normalized clock, 8 ticks per grid interval.
    return tuple(x.to(device) for x in (8 * h["steps"], h["text"], h["features"]))


def restore(folder, arm, qwen, device="cpu"):
    if arm not in ARMS:
        raise ValueError(arm)
    folder = Path(folder)
    state = torch.load(folder / (arm + ".pt"), map_location="cpu", weights_only=True)
    net = GreedyEstimator(
        table(qwen), Config(**state["model"]), Tower(**state["tower"])
    )
    net.load_state_dict(state["weights"], strict=True)
    return net.to(device).eval(), load_history(folder.parent / state["bank"], device)


def report_test(net, h, hard, te):
    scores, test = evaluate(net, h, hard, te)
    # Clock ticks -> actual fine-tuning update numbers for the report.
    scores = {str(int(key) // 8): v for key, v in scores.items()}
    for v in scores.values():
        v["neighbor_steps"] = [n // 8 for n in v["neighbor_steps"]]
    report = {
        key: sum(s[key] for s in scores.values()) / len(scores)
        for key in ("ce", "tv", "kl", "mass", "neighbor_tv", "pooled_tv")
    }
    report.update(final=scores[str(STEPS)], by_step=scores)
    return report, test


def train(out, bank, commit):
    info = json.loads((bank / "config.json").read_text())
    assert (
        info["checks"] == STEPS
        and info["query_activations"] is False
        and info["cold"] == COLD
    )
    assert json.loads((bank / "progress.json").read_text())["stage"] == "Verified"
    tr, va, te = splits()
    # Earlier held-out steps are unused. Both arms are evaluated on exact greedy rates.
    va = va[va > COLD]
    te = te[te > COLD]
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    cfg = dict(
        model=asdict(CFG),
        tower=asdict(Tower(lr=PEAK)),
        query_activations=False,
        bank=bank.name,
        training=tr.tolist(),
        validation=va.tolist(),
        testing=te.tolist(),
        seed=SEED + 7,
        clock_scale=8,
        min_delta=MIN_DELTA,
        patience=PATIENCE,
        cap=CAP,
        check=CHECK,
    )
    native.write(out / "config.json", cfg)
    native.write(out / "progress.json", dict(step=0, stage="Loading paired labels"))
    commit()
    h = load_history(bank, "cuda")
    hard, soft = [
        torch.load(bank / key, map_location="cpu", weights_only=True)
        for key in ("winners.pt", "annealed.pt")
    ]
    assert hard.shape == soft.shape == (STEPS + 1, 1024, 5)
    assert (
        torch.equal(hard[COLD:], soft[COLD:])
        and native.safe(hard).all()
        and native.safe(soft).all()
    )
    labels = dict(greedy=hard[tr].cuda(), annealed=soft[tr].cuda())
    ids = torch.randperm(1024, generator=torch.Generator().manual_seed(SEED + 22))[:128]
    valid = hard[va][:, ids].flatten(0, 1).cuda()
    valid_t = va.repeat_interleave(len(ids)).cuda()
    # Live calibration uses the entire finite prompt law at the last validation
    # checkpoint. Never expose test labels to the training loop or dashboard.
    live_y, live_counts = hard[va[-1]].unique(dim=0, return_counts=True)
    live_t = torch.full((len(live_y),), int(va[-1]), device="cuda")
    live = dict(
        index=int(va[-1]), tokens=live_y.tolist(), counts=live_counts.tolist(), pred={}
    )
    live_y = live_y.cuda()
    tr = tr.cuda()
    w = table().cuda()
    nets = {}
    opts = {}
    rows = []
    lr = 0.0006
    best = {a: float("inf") for a in ARMS}
    best_step = {a: 0 for a in ARMS}
    anchor = best.copy()
    total = {a: 0.0 for a in ARMS}
    stale = {a: 0 for a in ARMS}
    for arm in ARMS:
        torch.manual_seed(SEED + 7)
        net = GreedyEstimator(w, CFG, Tower(lr=PEAK)).cuda()
        nets[arm] = net
        opts[arm] = torch.optim.AdamW(
            net.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98), fused=True
        )
    assert all(
        torch.equal(x, y)
        for x, y in zip(nets["greedy"].parameters(), nets["annealed"].parameters())
    )
    rng = torch.Generator(device="cuda").manual_seed(SEED + 33)

    def publish(stage):
        r = dict(
            stage=stage,
            step=step,
            best=best,
            best_step=best_step,
            stale=stale,
            rows=rows,
            seconds=round(time.monotonic() - start, 1),
        )
        native.write(out / "progress.json", r)
        native.write(out / "live.json", dict(step=step, **live))
        print(stage, rows[-1], stale, r["seconds"], flush=True)
        commit()

    for step in range(1, CAP + 1):
        which = torch.randint(1024, (len(tr),), device="cuda", generator=rng)
        row = dict(step=step, lr=lr)
        for arm in ARMS:
            opt = opts[arm]
            net = nets[arm].train()
            opt.param_groups[0]["lr"] = lr * min(1.0, step / 64)
            opt.zero_grad(set_to_none=True)
            y = labels[arm][torch.arange(len(tr), device="cuda"), which]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ce(net, net.memory(h), tr, y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total[arm] += loss.item()
            if step % CHECK:
                continue
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                memory = net.memory(h)
                val = -log_rates(net, memory, valid_t, valid).mean().item() / 5
                live["pred"][arm] = (
                    log_rates(net, memory, live_t, live_y).cpu().tolist()
                )
            if not math.isfinite(val):
                raise ArithmeticError("Nonfinite validation CE")
            row[arm] = dict(train=total[arm] / CHECK, val=val)
            total[arm] = 0.0
            if val < best[arm]:
                best[arm], best_step[arm] = val, step
                native.save(
                    out / (arm + ".pt"),
                    dict(
                        weights=net.state_dict(),
                        step=step,
                        validation_ce=val,
                        arm=arm,
                        **cfg,
                    ),
                )
            if val < anchor[arm] - MIN_DELTA:
                anchor[arm], stale[arm] = val, 0
            else:
                stale[arm] += 1
        if step % CHECK:
            continue
        rows.append(row)
        if min(stale.values()) in (4, 8):
            lr = max(0.000015, lr * 0.4)
        publish("Training")
        if min(stale.values()) >= PATIENCE:
            break
    reason = "Validation plateau" if min(stale.values()) >= PATIENCE else "Update cap"
    publish("Scoring held-out greedy outcomes")
    result = dict(
        reason=reason, updates=step, best_validation=best, best_step=best_step
    )
    test = {}
    for arm in ARMS:
        snapshot = torch.load(
            out / (arm + ".pt"), weights_only=True, map_location="cpu"
        )
        nets[arm].load_state_dict(snapshot["weights"], strict=True)
        result[arm], test[arm] = report_test(nets[arm].eval(), h, hard, te)
    assert torch.equal(test["greedy"]["keys"], test["annealed"]["keys"])
    native.save(out / "test.pt", test)
    native.write(out / "metrics.json", result)
    publish(reason)
    return {a: [result[a]["ce"], result[a]["tv"]] for a in ARMS}
