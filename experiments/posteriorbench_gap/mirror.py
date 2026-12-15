"""Independent forward and reverse estimators on the shared 15-prompt Qwen split."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math
import time

import torch
from torch.utils._pytree import tree_map

from .multiprompt import plan_block
from .model import Config
from .multiprompt import (PromptEstimator, SEED, LR, SPLITS, atomic, checked_material,
                          corpus, prepare_cache, make_backward, sample, monitor, package_rates)


PARAMETERS = {1024: 820_978_661, 2048: 3_074_311_141}


def dimensions(text, width=1024):
    native_width, depth = text["hidden_size"], text["num_hidden_layers"]
    heads = text["num_attention_heads"]
    if (native_width, depth, heads, text["vocab_size"]) != (1024, 24, 8, 248320):
        raise ValueError("Different Qwen text tower")
    if width not in PARAMETERS:
        raise ValueError("Unsupported estimator width")
    return Config(2, 48, text["vocab_size"], native_width, depth, width=width, depth=depth,
                  heads=heads, mirror_native=True, normalize_exchange=True)


def copy_cpu(obj):
    # Freeze AdamW and all parameters before the next optimizer update.
    return tree_map(lambda x: x.detach().to("cpu", copy=True) if torch.is_tensor(x) else x, obj)


def write_checkpoint(root, previous_slot, snap, commit):
    """Publish the rolling checkpoint only after the entire new slot has been written."""
    slot = "b" if previous_slot == "a" else "a"
    path = root / (slot + ".pt")
    atomic(path, snap)
    commit()
    marker = dict(step=snap["step"], best=snap["best_snapshot"]["step"],
                  slot=slot, size=path.stat().st_size)
    atomic(root/"cursor.json", marker)
    commit()
    print("Restart checkpoint committed", marker, flush=True)
    return slot


def read_checkpoint(root):
    if not (root/"cursor.json").exists():
        return None, None
    cursor = json.loads((root/"cursor.json").read_text())
    path = root/(cursor["slot"]+".pt")
    if path.stat().st_size != cursor["size"]:
        raise RuntimeError("Incomplete restart checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["step"] != cursor["step"] or saved["best_snapshot"]["step"] != cursor["best"]):
        raise RuntimeError("Checkpoint metadata mismatch")
    return saved, cursor["slot"]


def publish(root, series, rates, commit):
    atomic(root/"dashboard_rates.json", rates)
    tmp = root/"history.tmp"
    tmp.write_text("".join(json.dumps(x,allow_nan=False)+"\n" for x in series))
    tmp.replace(root/"history.jsonl")
    commit()


def check_reference(reference, settings, digests, assignments, plans):
    """Compare the wider fit with the saved reference before exposing activations."""
    baseline = json.loads((reference / "settings.json").read_text())["settings"]
    vary = {"width", "parameters", "steps", "total_examples", "plan_seed"}
    if baseline["width"] != 1024 or any(
        settings[k] != baseline[k] for k in settings.keys() - vary
    ):
        raise ValueError("Different reference experiment settings")
    original = torch.load(reference / "splits.pt", weights_only=True, map_location="cpu")
    if original["digests"] != digests or any(
        not torch.equal(original["assignments"][p][s], assignments[p][s])
        for p in settings["prompts"] for s in SPLITS
    ):
        raise ValueError("Different reference corpus or splits")
    if baseline["plan_seed"] == settings["plan_seed"]:
        if json.loads((reference / "mask_budget.json").read_text()) != plans:
            raise ValueError("Different reference mask schedule")
        print("Verified reference data, splits and all prompt mask digests", flush=True)


def run(prompts, root, target, commit, width=1024):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    source = Path("/data")
    root.mkdir(exist_ok=True, parents=True)
    if len(prompts) != 15 or len(set(prompts)) != 15:
        raise ValueError("Expected the same 15 training prompts")
    digests = checked_material(source, prompts)
    cfg = dimensions(json.loads((source/"qwen/config.json").read_text())["text_config"], width)
    banks = [corpus(source, p) for p in prompts]
    assignments = {pid:b["splits"] for pid,b in zip(prompts,banks, strict=True)}
    counts = {s:sum(len(b["splits"][s]) for b in banks) for s in SPLITS}
    if counts["train"] != 38208:
        raise ValueError("Different training split")
    saved, slot = read_checkpoint(root)
    previous = saved["step"] if saved else 0
    if previous == target:
        return
    order, offset, seed = plan_block(banks, previous)
    if previous + len(order) - offset != target:
        raise ValueError("Target must complete exactly this pass")
    plans = {p:b["mask_plan"]["audit"] for p,b in zip(prompts,banks,strict=True)}
    model = PromptEstimator(cfg, prompts).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=LR, fused=True)
    settings = dict(task="sampled50", mode="permutation", steps=target,
                    width=cfg.width, depth=cfg.depth, heads=cfg.heads, prompts=prompts,
                    seed=SEED, batch=64, lr=LR, warmup=128, interval=512,
                    masks_per_record=64, total_examples=target*64,
                    mirror_native=True, native=True, normalize_exchange=True,
                    dev_factors_per_row=2, engine="graph-bf16", plan_seed=seed,
                    parameters=sum(p.numel() for p in model.parameters()))
    if settings["parameters"] != PARAMETERS[width] or model.taps != list(range(cfg.depth)):
        raise RuntimeError("Estimator no longer matches the preflight")
    if width == 2048:
        check_reference(root.with_name("qwen-15-w1024-mirror"), settings, digests,
                        assignments, plans)
    meta = dict(prompt_id="15 prompts", raw=4096*15, native_retained=sum(counts.values()),
                counts=counts, n=cfg.inputs, m=cfg.outputs)
    best = float("inf")
    best_snap = None
    series, rates, samplers = [], {}, None
    if saved:
        if (cfg != Config.from_checkpoint(saved["config"]) or saved["prompts"] != prompts
                or saved["digests"] != digests or saved["settings"] | {
                    k:settings[k] for k in ("steps","total_examples","plan_seed")} != settings):
            raise ValueError("Changing training inputs or checkpoint configuration")
        if any(not torch.equal(assignments[p][s],saved["assignments"][p][s])
               for p in prompts for s in SPLITS):
            raise ValueError("Split changed")
        if offset and (order != saved["order"] or plans != saved["plans"]):
            raise ValueError("Changed mask schedule")
        for i,bank in enumerate(banks):
            plan = bank["mask_plan"]
            expected = plan["cursor"] if offset else len(plan["index"])
            if saved["plan_cursors"][i] != expected:
                raise ValueError("Wrong sampler position")
        model.load_state_dict(saved["weights"])
        optim.load_state_dict(saved["optimizer"])
        samplers = saved["samplers"]
        best_snap = saved["best_snapshot"]
        series = saved["history"]
        rates = json.loads(saved["dashboard_json"])
        selected = min(series,key=lambda row:row["dev_output_nats"])
        best = selected["dev_output_nats"]
        if (series[-1]["step"] != previous or rates["best"] != best_snap["step"]
                or best_snap["step"] != selected["step"]):
            raise ValueError("Inconsistent validation history")
        del saved
        print("Resumed update", previous, "on", torch.cuda.get_device_name(), flush=True)
    else:
        atomic(root/"splits.pt",dict(digests=digests,assignments=assignments))
    atomic(root/"settings.json",dict(settings=settings,meta=meta))
    atomic(root/"mask_budget.json",plans)
    publish(root,series,rates,commit)
    print("Setup",settings, "device",torch.cuda.get_device_name(),flush=True)
    audit = []
    for i,b in enumerate(banks):
        row = prepare_cache(b, order.count(i), SEED+10*i, source)
        if b["meta"]["vocab"] != cfg.vocab or b["cache"].shape[1:] != (cfg.native_depth, cfg.native_width):
            raise ValueError("Native replay shape mismatch")
        if samplers:
            b["draw"].set_state(samplers[i][0])
            b["rng"].set_state(samplers[i][1])
        audit.append(row)
        print("Prepared",i+1,row["prompt"],row["mb"],"MB",flush=True)
    atomic(root/"audit.json",audit)
    torch.cuda.empty_cache()
    back = make_backward(model, settings["engine"])
    start = time.monotonic() - (series[-1]["seconds"] if series else 0.)
    losses, grads, pending = [], [], None
    with ThreadPoolExecutor(max_workers=1) as writer:
        for step,i in enumerate(order[offset:],previous+1):
            model.train()
            model.active = i
            optim.param_groups[0]["lr"] = LR*min(1.,step/settings["warmup"])
            loss,grad = back(*sample(banks[i],cfg,settings["engine"]))
            if not torch.isfinite(loss):
                raise ArithmeticError(f"Nonfinite loss at {step}")
            optim.step()
            losses.append(loss.detach())
            grads.append(grad.detach())
            if step in (previous+1,previous+16) or step % 128 == 0:
                print("Update",step,float(loss),float(grad),"peak GiB",
                      round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
            if step not in (1,128,target) and step % settings["interval"]:
                continue
            dev,points = monitor(model,banks)
            nll = sum(dev.values())/len(dev)
            if not math.isfinite(nll):
                raise ArithmeticError(f"Nonfinite validation loss at {step}")
            log = dict(step=step, masked_examples=step*64, dev_output_nats=nll,
                       dev_by_prompt=dev, lr=optim.param_groups[0]["lr"],
                       train_nats=float(torch.stack(losses).mean()),
                       max_grad_norm=float(torch.stack(grads).max()),
                       seconds=round(time.monotonic()-start,2))
            series.append(log)
            losses.clear()
            grads.clear()
            snap = None
            if nll < best:
                best = nll
                snap = dict(**copy_cpu(model.snapshot()), prompts=prompts, settings=settings, step=step)
                best_snap = snap
            package_rates(rates,step,best_snap["step"],points)
            if step==target and any(b["mask_plan"]["cursor"]!=len(b["mask_plan"]["index"]) for b in banks):
                raise RuntimeError("Incomplete per-record mask budget")
            publish(root,series,rates,commit)
            print("Dashboard",step,"dev",nll,"best",best_snap["step"],flush=True)
            if step == target or step == 128 or step % 2048 == 0:
                if pending:
                    slot = pending.result()
                if snap is None:
                    snap = dict(**copy_cpu(model.snapshot()), prompts=prompts, settings=settings, step=step)
                state = dict(**snap, optimizer=copy_cpu(optim.state_dict()), order=order,
                             digests=digests, assignments=assignments, plans=plans,
                             plan_cursors=[b["mask_plan"]["cursor"] for b in banks],
                             samplers=[(b["draw"].get_state(),b["rng"].get_state()) for b in banks],
                             best_snapshot=best_snap, history=list(series),
                             dashboard_json=json.dumps(rates, allow_nan=False,separators=(",",":")))
                pending = writer.submit(write_checkpoint,root,slot,state,commit)
                del state
        pending.result()
