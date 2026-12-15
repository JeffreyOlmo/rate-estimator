"""Checkpoint handoffs between consecutive Modal training blocks."""
import json
from pathlib import Path
import shutil
import tempfile

import torch

from .modal_replay import digest
from .multiprompt import atomic
from .prepare import check_bank
from .sampled import attach, replay
from .train import fit, load_bank


FILES = ("settings.json", "history.jsonl", "dashboard_rates.json", "last.pt", "best.pt")
EXTRA = ("splits.pt", "mask_budget.json", "audit.json")


def snapshot(source, dest, width):
    dest.mkdir(exist_ok=True, parents=True)
    for name in FILES + (EXTRA if width == 64 else ()):
        temp = dest / (name + ".new")
        shutil.copyfile(source / name, temp)
        temp.replace(dest / name)


def single(prior, work, target, save):
    torch.set_num_threads(1)
    bank = load_bank(Path("/previous/bank.pt"))
    for name, expected in bank["meta"]["digests"].items():
        if name.startswith("qwen/") and digest(Path("/") / name) != expected:
            raise ValueError(f"Unexpected Qwen file {name}")
    saved = torch.load(prior / "last.pt", weights_only=True, mmap=True, map_location="cpu")
    check_bank(bank, saved)
    opts = saved["settings"]
    if opts["width"] != 256 or opts["mode"] != "permutation" or opts["batch"] != 4:
        raise ValueError("Expected the original single-prompt width-256 experiment")
    print("Continuing", saved["step"], "through", target, flush=True)
    replay(bank, Path("/"), work, target, opts["batch"], opts["seed"],
           modes=(opts["mode"],), device="cuda", resume=saved)
    attach(bank, work, opts["mode"], target, opts["batch"], opts["seed"])
    del saved
    fit(bank, work / "train", target, opts["batch"], opts["lr"], opts["depth"],
        opts["seed"], opts["mode"], False, "cuda", opts["interval"],
        resume_from=prior/"last.pt", width=opts["width"], warmup=opts["warmup"],
        inherit_history=True, on_checkpoint=save)


def plan_block(banks, previous, batch_size=64):
    """Regenerate exactly on retry. Start a fresh plan after all visits."""
    from .fixed_masks import make_plan, interleave
    from .multiprompt import SEED

    stride = sum(len(b["splits"]["train"]) for b in banks)
    block, offset = divmod(previous, stride)
    seed = SEED + block * 1_000_000
    for i, b in enumerate(banks):
        b["batch_size"] = batch_size
        b["mask_plan"] = make_plan(b, seed + 10*i, batch_size)
    order = interleave([b["mask_plan"] for b in banks], batch_size, seed + 100)
    for i in order[:offset]:
        banks[i]["mask_plan"]["cursor"] += batch_size
    return order, offset, seed


def multi(prior, work, target, save, *, resume_engine=None, evaluate_at=None):
    import math
    import time
    from .model import Config
    from .multiprompt import (PromptEstimator, corpus, checked_material, prepare_cache,
                              sample, monitor, package_rates, SEED, SPLITS, make_backward)

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(SEED)
    source = Path("/data")
    info = json.loads((prior/"settings.json").read_text())
    saved = torch.load(prior/"last.pt", weights_only=True, map_location="cpu")
    cfg = Config.from_checkpoint(saved["config"])
    previous = saved["step"]
    settings = saved["settings"].copy()
    prompts = settings["prompts"]
    if (cfg.width != 64 or settings != info["settings"] or list(saved["prompts"]) != prompts
            or len(set(prompts)) != 15 or settings["masks_per_record"] != 64
            or settings["batch"] != 64 or settings["seed"] != SEED):
        raise ValueError("Unexpected multi-prompt checkpoint")
    splits = torch.load(prior/"splits.pt", weights_only=True, map_location="cpu")
    if splits["digests"] != checked_material(source, prompts):
        raise ValueError("Different frozen inputs")
    banks = [corpus(source,p) for p in prompts]
    order, offset, seed = plan_block(banks, previous)
    if (len(order) != len(saved["order"]) or (offset and saved["order"] != order)
            or previous + len(order) - offset != target):
        raise ValueError("Incorrect training order or target")
    audit = json.loads((prior/"mask_budget.json").read_text())
    for i, (pid, b) in enumerate(zip(prompts, banks, strict=True)):
        if any(not torch.equal(b["splits"][s], splits["assignments"][pid][s]) for s in SPLITS):
            raise ValueError("Different prompt split")
        plan = b["mask_plan"]
        expected = plan["cursor"] if offset else len(plan["index"])
        if saved["plan_cursors"][i] != expected or (offset and audit[pid] != plan["audit"]):
            raise ValueError("Invalid prior mask plan")
    series = [json.loads(x) for x in (prior/"history.jsonl").read_text().splitlines()]
    rates = json.loads((prior/"dashboard_rates.json").read_text())
    winner = min(series, key=lambda x:x["dev_output_nats"])
    best, best_step = winner["dev_output_nats"], winner["step"]
    selected = torch.load(prior/"best.pt", map_location="cpu", weights_only=True)
    steps = [x["step"] for x in series]
    if (steps != sorted(set(steps)) or steps[-1] != previous
            or rates["best"] != best_step or selected["step"] != best_step
            or list(selected["prompts"]) != prompts
            or any(list(map(int, rates[s]["scores"])) != steps for s in ("dev","test"))):
        raise ValueError("Inconsistent checkpoint history")
    settings.update(steps=target, total_examples=target*64, plan_seed=seed)
    if resume_engine is not None:
        if resume_engine != "graph" or not offset or target != saved["settings"]["steps"]:
            raise ValueError("Expected an in-progress fixed-mask fit and the FP32 graph engine")
        settings.update(engine=resume_engine, engine_start=previous + 1)
        print("Verified splits, plans, prompt order and sampler cursors at", previous,
              "of", target, "engine", resume_engine, flush=True)
    atomic(work/"settings.json", dict(meta=info["meta"], settings=settings))
    atomic(work/"mask_budget.json", {p:b["mask_plan"]["audit"] for p,b in zip(prompts,banks,strict=True)})
    for name in ("splits.pt","best.pt","history.jsonl"):
        shutil.copyfile(prior/name, work/name)
    model = PromptEstimator(cfg, prompts).cuda()
    model.load_state_dict(saved["weights"])
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"], fused=True)
    opt.load_state_dict(saved["optimizer"])
    if resume_engine is not None:
        if not opt.state or any(int(s["step"]) != previous for s in opt.state.values()):
            raise ValueError("AdamW state does not match the fixed-mask checkpoint")
        print("Restored model and AdamW at", previous, "best", best_step, flush=True)
    audit = []
    for i,b in enumerate(banks):
        row = prepare_cache(b, order.count(i), SEED + 10*i, source)
        draw_state, mask_state = saved["samplers"][i]
        b["draw"].set_state(draw_state)
        b["rng"].set_state(mask_state)
        if b["meta"]["vocab"] != cfg.vocab or b["cache"].shape[1:] != (cfg.native_depth, cfg.native_width):
            raise ValueError("Different subject model")
        audit.append(row)
        print("Prepared", prompts[i], flush=True)
    atomic(work/"audit.json",audit)
    del saved, selected
    torch.cuda.empty_cache()
    start = time.monotonic() - series[-1]["seconds"]
    engine = settings.get("engine", "dense")
    backward = make_backward(model, engine)
    losses, norms = [], []
    for step, i in enumerate(order[offset:], previous + 1):
        model.train()
        model.active = i
        opt.param_groups[0]["lr"] = settings["lr"] * min(step/settings["warmup"], 1.)
        loss, grad = backward(*sample(banks[i], cfg, engine))
        norms.append(grad.detach())
        losses.append(loss.detach())
        opt.step()
        if resume_engine is not None and step in (previous + 1, previous + 32):
            if backward.__self__.graph is None or not torch.isfinite(loss):
                raise RuntimeError("Expected a successful FP32 graph update")
            print("FP32 CUDA graph update", step, "loss", float(loss), "grad norm", float(grad), flush=True)
        if step % settings["interval"] and step != target:
            continue
        dev, points = monitor(model, banks)
        nll = sum(dev.values())/len(dev)
        if not math.isfinite(nll):
            raise ArithmeticError("Nonfinite dev loss")
        log = dict(step=step, masked_examples=step*64, dev_output_nats=nll, dev_by_prompt=dev,
                   lr=opt.param_groups[0]["lr"], train_nats=float(torch.stack(losses).mean()),
                   max_grad_norm=float(torch.stack(norms).max()), seconds=round(time.monotonic()-start, 2))
        losses.clear()
        norms.clear()
        snap = dict(**model.snapshot(), prompts=prompts, settings=settings, step=step)
        if nll < best:
            best, best_step = nll, step
            atomic(work/"best.pt",snap)
        atomic(work/"last.pt", dict(**snap, optimizer=opt.state_dict(), order=order,
                                  plan_cursors=[b["mask_plan"]["cursor"] for b in banks],
                                  samplers=[(b["draw"].get_state(), b["rng"].get_state()) for b in banks]))
        package_rates(rates, step, best_step, points)
        atomic(work/"dashboard_rates.json", rates)
        with (work/"history.jsonl").open("a") as f:
            f.write(json.dumps(log, allow_nan=False)+"\n")
        if step == target and any(b["mask_plan"]["cursor"] != len(b["mask_plan"]["index"]) for b in banks):
            raise ValueError("Incomplete mask budget")
        save(work, step, best_step)
    if evaluate_at is not None:
        from .multiprompt import evaluate

        result = evaluate(model,banks,evaluate_at,best_step)
        atomic(evaluate_at/"metrics.json",result)


def run_block(width, root, origin, target, commit):
    """The cursor only advances once the inactive slot is complete."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cursor = root / "cursor.json"
    state = json.loads(cursor.read_text()) if cursor.exists() else {}
    if state.get("step", 0) >= target:
        return False
    parent = root / state["slot"] if state else Path(origin)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        prior = work / "prior"
        snapshot(parent, prior, width)

        def save(out, step, best):
            # Keep the previous complete checkpoint while the new one is uploading.
            if width == 256 and step % 256 and step != target and step != 2432:
                return
            slot = "b" if state.get("slot") == "a" else "a"
            snapshot(out, root / slot, width)
            state.update(slot=slot, width=width, step=step, best=best, target=target)
            atomic(cursor, state)
            commit()
            print("Committed", state, flush=True)

        if width == 256:
            single(prior, work, target, save)
        else:
            multi(prior, work, target, save)
        if state.get("step") != target:
            raise RuntimeError("Missing end-of-block checkpoint")
    return True
