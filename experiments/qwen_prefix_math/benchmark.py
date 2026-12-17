"""Optimize mean success only after the paired, held-out CE stopping rule fires."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json

import torch
from torch.utils.flop_counter import (
    FlopCounterMode,
    sdpa_backward_flop_count,
    sdpa_flop_count,
)

from experiments.rare_arc.qwen import native
from . import compute
from .analysis import analyze
from .bank import Bank, cpu_state, load_inputs
from .baselines import rl_step
from .estimate import open_bank
from .eval_math import evaluate
from .reader import Reader, channels, compact, memory
from .subject import Subject


@dataclass(frozen=True)
class Plan:
    n: int = 512
    attempts: int = 4
    batch: int = 16
    eval_batch: int = 32
    lr: float = 0.0005
    seed: int = 18254


def prices(bc, cue, choices, plan):
    # One prefill per problem, also for repeated attempts on the same problem.
    def price(k):
        return compute.generate(
            1,
            bc.prefix,
            bc.reasoning,
            len(cue),
            k,
            bc.rank,
            len(choices),
            fallback=True,
        )

    single, sampled = price(1), price(plan.attempts)
    return dict(single=single, sampled=sampled, cap=plan.n * (sampled - single))


def batches(rows, plan):
    rng = torch.Generator().manual_seed(plan.seed)
    if len(rows["x"]) % plan.batch:
        raise ValueError("Choose a batch dividing the training panel")
    while True:
        for ids in torch.randperm(len(rows["x"]), generator=rng).split(plan.batch):
            yield rows["x"][ids], rows["y"][ids]


def counter():
    aten = torch.ops.aten
    rules = {
        aten._scaled_dot_product_flash_attention_for_cpu: lambda *a,
        **kw: sdpa_flop_count(*a[:3]),
        aten._scaled_dot_product_flash_attention_for_cpu_backward: lambda *a,
        **kw: sdpa_backward_flop_count(*a[:4]),
    }
    return FlopCounterMode(display=False, custom_mapping=rules)


def trial(model, reader, history, anchor, x, y, measure=False):
    """One backward pass. Only the newest post-update history entry is live.

    After each optimization step, re-read an old training example group with
    the new adapter. This is a deterministic probe at a fixed token history.
    No new rollout or label is inferred from the archived trajectory.
    """
    cfg = reader.cfg
    if len(history) != cfg.history or any(p.requires_grad for p in reader.parameters()):
        raise ValueError("Expected a full history and a frozen reader")
    device = x.device.type
    with counter() if measure else nullcontext() as meter:
        with torch.no_grad():
            upcoming = dict(
                tokens=anchor["tokens"],
                base=anchor["base"],
                pre=model.adapt(anchor["base"]),
            )
        live = model.adapt(history[-1]["base"])
        pack = memory(history, cfg, live)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = reader(x, pack)
        success = logits.float().softmax(-1).gather(1, y[:, None]).mean()
        if measure:
            forward = meter.get_total_flops()
        (-success).backward()
    price = None
    if measure:
        counts = {str(k): v for k, v in meter.get_flop_counts()["Global"].items()}
        total = meter.get_total_flops()
        if not total > forward > 0 or not any(
            "attention" in k or "bmm" in k for k in counts
        ):
            raise ArithmeticError("Incomplete attention or gradient accounting")
        price = dict(total=total, forward=forward, backward=total - forward, ops=counts)
    # Freeze the previous record, including its actual post-update measurement.
    last = dict(history[-1], trace=channels(history[-1], live.detach(), cfg))
    updated = [*history[:-1], last, dict(upcoming, trace=None)][-cfg.history :]
    return success.detach(), updated, price


def distance(model, origin):
    return float(
        torch.stack(
            [
                (v - origin[k]).square().sum()
                for k, v in model.adapter.state_dict().items()
            ]
        )
        .sum()
        .sqrt()
    )


@torch.no_grad()
def project(model, origin, radius):
    """Limit both methods to one observed fine-tuning displacement from start."""
    d = distance(model, origin)
    if d > radius:
        for k, v in model.adapter.state_dict().items():
            v.copy_(torch.lerp(origin[k], v, radius / d))
    return min(radius, d)


def optimize(
    model,
    rows,
    plan,
    cap,
    radius,
    progress,
    name,
    *,
    reader=None,
    archive=None,
    bc=None,
    cue=None,
    choices=None,
    deferred=None,
):
    dev = model.table.device
    start = {k: v.clone() for k, v in model.adapter.state_dict().items()}
    opt = torch.optim.AdamW(model.adapter.parameters(), lr=plan.lr, weight_decay=0.01)
    rng = torch.Generator(device=dev).manual_seed(plan.seed + 1)
    price = None
    if reader is not None:
        history = archive[-reader.cfg.history :]
    else:
        upper = compute.generate(
            1,
            bc.prefix,
            bc.reasoning,
            len(cue),
            plan.attempts,
            bc.rank,
            len(choices),
            fallback=True,
        )
        upper += compute.replay(plan.attempts, bc.reasoning, bc.rank, len(choices))
    log, spent, midpoint = [], 0, None
    for step, (x, y) in enumerate(batches(rows, plan), 1):
        if reader is None:
            n = min(len(x), (cap - spent) // upper)
            if not n:
                break
            row = rl_step(
                model,
                opt,
                x[:n].to(dev),
                y[:n].to(dev),
                bc.reasoning,
                rng,
                cue,
                choices,
                k=plan.attempts,
            )
        else:
            if price and spent + price["total"] > cap:
                break
            opt.zero_grad(set_to_none=True)
            success, history, cost = trial(
                model,
                reader,
                history,
                archive[(step - 1) % len(archive)],
                x.to(dev),
                y.to(dev),
                measure=price is None,
            )
            if price is None:
                price = cost
                if price["total"] > cap:
                    raise ValueError("Budget cannot pay for one estimator step")
            g = torch.nn.utils.clip_grad_norm_(
                model.adapter.parameters(), 1.0, error_if_nonfinite=True
            )
            if step == 1 and not g > 0:
                raise ArithmeticError("No gradient to Qwen from the estimator")
            opt.step()
            row = dict(success=float(success), grad_norm=float(g), flops=price["total"])
        spent += row["flops"]
        if spent > cap:
            raise ArithmeticError("Budget exceeded")
        row.update(step=step, spent=spent, distance=project(model, start, radius))
        log.append(row)
        if midpoint is None and spent >= cap // 3:
            midpoint = dict(step=step, spent=spent, weights=cpu_state(model))
        if step == 1 or step % (128 if reader is not None else 4) == 0:
            progress(dict(stage="optimize", method=name, **row))
    if not log:
        raise ValueError("No affordable step")
    if reader is not None and deferred is not None:
        deferred[name] = (reader, history)
    return dict(
        steps=len(log), spent=spent, remaining=cap - spent, profile=price, trace=log
    ), midpoint


def require_fit(parent):
    report = json.loads((parent / "rates.json").read_text())
    if not report.get("converged") or not all(
        report["runs"][str(s)]["converged"] for s in report["seeds"]
    ):
        raise RuntimeError("Both paired fits must plateau before downstream math")
    return report


@torch.no_grad()
def transfer(model, states, archive, deferred, x, y, questions):
    """Compare predicted and realized changes on held-out prompts after lock-in."""
    dev = model.table.device
    idx = torch.arange(len(x))
    original = cpu_state(model)

    def predictions(reader, history, weights):
        model.adapter.load_state_dict(weights)
        live = model.adapt(history[-1]["base"])
        pack = memory(history, reader.cfg, live)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            return torch.cat(
                [reader(rows.to(dev), pack).softmax(-1).cpu() for rows in x.split(16)]
            )

    def observed(name):
        return torch.tensor([q["methods"][name]["probs"] for q in questions]).mean(1)

    report = {}
    try:
        for name, (reader, history) in deferred.items():
            before = predictions(reader, archive, states["start"])
            after = predictions(reader, history, states[name])
            # Equal context, change the live tap alone as a negative control.
            reset = predictions(reader, history, states["start"])
            delta = after - before
            actual = observed(name) - observed("start")
            a, b = delta[idx, y], actual[idx, y]
            corr = torch.corrcoef(torch.stack([a, b]))[0, 1]
            report[name] = dict(
                predicted_gain=float(a.mean()),
                realized_gain=float(b.mean()),
                predicted_change_tv=float(delta.abs().sum(1).mean() / 2),
                live_only_tv=float((after - reset).abs().sum(1).mean() / 2),
                correlation=float(corr) if corr.isfinite() else None,
                mse=float((actual - delta).square().mean()),
                no_change_mse=float(actual.square().mean()),
            )
    finally:
        model.adapter.load_state_dict(original)
    return report


def run(out, parent, progress, plan=Plan()):
    torch.set_float32_matmul_precision("high")
    report = require_fit(parent)
    data, cfg = open_bank(parent.parent / report["source"])
    if asdict(cfg) != report["reader"]:
        raise ValueError("Reader configuration changed since fitting")
    bc, cue, choices = Bank(**data["config"]), data["cue"], data["choices"]
    model = Subject.load(rank=bc.rank)
    inputs = load_inputs(bc)
    rows = inputs["train"]
    archive = [compact(r, model.table, cfg) for r in data["records"]]
    cost = prices(bc, cue, choices, plan)
    radius = float(
        torch.stack(
            [(v - data["initial"][k]).square().sum() for k, v in data["final"].items()]
        )
        .sum()
        .sqrt()
    )
    summary = dict(
        source=parent.name,
        bank=report["source"],
        plan=asdict(plan),
        prices=cost,
        radius=radius,
        runs={},
    )
    states = {"start": data["final"]}
    deferred = {}
    mid = {}
    arms = [("rl", None)]
    for s in report["seeds"]:
        arms.extend([(key, s) for key in ("fixed", "recursive")])
    for key, seed in arms:
        name = key if seed in (None, report["seeds"][0]) else f"{key}_{seed}"
        reader = None
        model.adapter.load_state_dict(states["start"])
        if seed is not None:
            path = parent / str(seed) / f"fit_{key}.pt"
            ckpt = torch.load(path, weights_only=True, map_location="cpu")
            if ckpt["step"] != report["runs"][str(seed)]["best"][key]["step"]:
                raise ValueError("Mismatched selected checkpoint")
            reader = Reader(model.table, cfg).to(model.table.device)
            reader.load_state_dict(ckpt["weights"])
            reader.requires_grad_(False).eval()
        run, midpoint = optimize(
            model,
            rows,
            plan,
            cost["cap"],
            radius,
            progress,
            name,
            reader=reader,
            archive=archive,
            bc=bc,
            cue=cue,
            choices=choices,
            deferred=deferred,
        )
        states[name] = cpu_state(model)
        if midpoint:
            mid[name + "_mid"] = midpoint.pop("weights")
            run["midpoint"] = midpoint
        run["flops_per_problem"] = cost["single"] + run["spent"] / plan.n
        summary["runs"][name] = run
        native.save(out / "adapters.pt", dict(states=states, midpoints=mid))
        native.write(out / "optimization.json", summary)
        progress(
            dict(stage="optimized", method=name, steps=run["steps"], spent=run["spent"])
        )
        del reader
    # Lock every adapter and training budget before consulting held-out labels.
    states.update(
        {k: v for k, v in mid.items() if k in {"rl_mid", "fixed_mid", "recursive_mid"}}
    )
    states["pretrained"] = data["initial"]
    torch.cuda.empty_cache()
    result = evaluate(
        model,
        inputs["test"],
        states,
        bc.reasoning,
        cue,
        choices,
        progress,
        out,
        n=plan.n,
        repeats=plan.attempts,
        batch=plan.eval_batch,
    )
    native.write(out / "benchmark.json", result)
    questions = json.loads((out / "questions.json").read_text())
    diagnostics = transfer(
        model,
        states,
        archive,
        deferred,
        inputs["test"]["x"][: plan.n],
        inputs["test"]["y"][: plan.n],
        questions,
    )
    native.write(out / "transfer.json", diagnostics)
    analyze(out)
    return dict(
        stage="benchmark_done",
        expected={k: v["expected"] for k, v in result["methods"].items()},
    )
