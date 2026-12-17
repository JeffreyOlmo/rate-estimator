"""Paired training on the same stream of prefix-conditioned continuation counts.

Example:
    models, report = fit_pair(net, batch_at, loss_fn, validate, folder, cfg)
    torch.save(models["fixed"].state_dict(), folder / "selected.pt")
    print(report["best"], report["cumulative_ce"], report["meta_grad_max"])

The validation panel and immutable nonpersistent buffers must be supplied again
on resume. Batch sampling must be a deterministic function of the 1-based step.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch

from experiments.checkpoint_grid.self_update import VectorRule

ARMS = ("fixed", "recursive")


@dataclass(frozen=True)
class FitConfig:
    steps: int = 2048
    lr: float = 0.001
    warmup: int = 64
    check: int = 64
    patience: int = 6
    min_delta: float = 0.002
    min_steps: int = 256
    horizon: int = 4
    meta_lr: float = 0.03
    seed: int = 1758
    checkpoint_every: int = 4  # validation intervals between full resume files

    def __post_init__(self):
        if (
            min(
                self.steps,
                self.check,
                self.patience,
                self.horizon,
                self.checkpoint_every,
            )
            < 1
        ):
            raise ValueError("Invalid step, patience or checkpoint setting")
        if min(self.warmup, self.min_steps) < 0 or not 0 <= self.min_delta < math.inf:
            raise ValueError("Invalid warmup or validation setting")
        if not (0 < self.lr < math.inf and 0 < self.meta_lr < math.inf):
            raise ValueError("Invalid learning rate")

    def rate(self, step):
        # No dependence on the final budget. A continuation keeps the same LR.
        return self.lr * min(1.0, step / max(1, self.warmup))


def _save(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(payload, allow_nan=False) + "\n")
    else:
        torch.save(payload, tmp)
    tmp.replace(path)


def _rule_state(rule):
    # Include partial forward sensitivities so resuming inside a block is exact.
    return dict(
        names=rule.names,
        iteration=rule.iteration,
        active_steps=rule.active_steps,
        optimizer=rule.optimizer.state_dict(),
        phi=rule.phi.detach(),
        meta=rule.meta.state_dict(),
        traces=rule.traces,
        adjoint=rule.adjoint,
    )


@torch.no_grad()
def _restore(rule, state):
    if state["names"] != rule.names:
        raise ValueError("Parameter order changed")
    rule.iteration = state["iteration"]
    rule.active_steps = state["active_steps"]
    rule.optimizer.load_state_dict(state["optimizer"])
    rule.phi.copy_(state["phi"])
    rule.meta.load_state_dict(state["meta"])
    rule.adjoint.copy_(state["adjoint"])
    rule.traces = {
        k: tuple(t.to(rule.params[k]) for t in pair)
        for k, pair in state["traces"].items()
    }


def _copy(net):
    # Avoid duplicating the pretrained token table. Nonpersistent buffers here
    # are immutable, persistent buffers (e.g. running statistics) are private.
    shared = {id(p): p for p in net.parameters() if not p.requires_grad}
    for mod in net.modules():
        for key in mod._non_persistent_buffers_set:
            tensor = mod._buffers[key]
            shared[id(tensor)] = tensor
    return deepcopy(net, shared)


@torch.no_grad()
def _validate(model, validate):
    score = validate(model.eval())
    if not isinstance(score, dict):
        score = dict(ce=score)
    if "ce" not in score or not math.isfinite(float(score["ce"])):
        raise ArithmeticError("Missing or nonfinite held-out CE")
    return {k: float(v) if torch.is_tensor(v) else v for k, v in score.items()}


def fit_pair(
    net,
    batch_at,
    loss_fn,
    validate,
    out,
    cfg=FitConfig(),
    *,
    resume=False,
    progress=None,
):
    """Return best models and a JSON-ready report. The supplied net is untouched.

    loss_fn(model, batch) returns one scalar mean CE over observed target tokens
    with their occurrence counts. It controls autocast and masking. validate(model)
    returns a scalar or a dict including 'ce' on a fixed validation panel. Both
    methods have to plateau before convergence is declared. Validation is never
    differentiated. Cumulative CE sums the actual *pre-update* losses.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "fit_last.pt"
    if not resume and any(out.glob("fit*.pt")):
        raise FileExistsError("Use a new fit directory or pass resume=True")
    models = {name: _copy(net) for name in ARMS}
    rules = {
        name: VectorRule(
            model, learned=name == "recursive", horizon=cfg.horizon, meta_lr=cfg.meta_lr
        )
        for name, model in models.items()
    }
    for model in models.values():
        model.zero_grad(set_to_none=True)
    device = next(net.parameters()).device
    report = dict(
        config=asdict(cfg),
        steps=0,
        converged=False,
        best={},
        checks=[],
        history=[],
        cumulative_ce={name: 0.0 for name in ARMS},
        meta_grad_max=0.0,
        meta_updates=0,
        meta_nonzero=0,
        min_cosine=1.0,
    )
    # A new minimum selects weights. Only a material gain resets patience.
    reference = {}
    selected = {}
    if resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        report = saved["report"]
        if report["config"] != {**asdict(cfg), "steps": report["config"]["steps"]}:
            raise ValueError("Only the step budget can change on resume")
        if cfg.steps < report["steps"]:
            raise ValueError("Step budget precedes checkpoint")
        report["config"] = asdict(cfg)
        reference, selected = saved["reference"], saved["selected"]
        for name in ARMS:
            models[name].load_state_dict(saved["weights"][name])
            _restore(rules[name], saved["rules"][name])
        del saved

    def seed_rng(seed):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.default_generators[device.index].manual_seed(seed)

    def check(t):
        metrics = {}
        for name, model in models.items():
            seed_rng(cfg.seed)
            metrics[name] = _validate(model, validate)
            ce = float(metrics[name]["ce"])
            if name not in report["best"] or ce < report["best"][name]["ce"]:
                report["best"][name] = dict(step=t, ce=ce)
                selected[name] = {
                    k: v.detach().to("cpu", copy=True)
                    for k, v in model.state_dict().items()
                }
            if t % cfg.check == 0 and (
                name not in reference or ce < reference[name]["ce"] - cfg.min_delta
            ):
                reference[name] = dict(step=t, ce=ce)
        stalled = {name: (t - reference[name]["step"]) // cfg.check for name in ARMS}
        report["converged"] = (
            t >= cfg.min_steps
            and t % cfg.check == 0
            and min(stalled.values()) >= cfg.patience
        )
        row = dict(
            step=t,
            metrics=metrics,
            ce={k: v["ce"] for k, v in metrics.items()},
            best=deepcopy(report["best"]),
            converged=report["converged"],
            stalled=stalled,
            cumulative_ce=report["cumulative_ce"].copy(),
            meta_grad_max=report["meta_grad_max"],
            meta_updates=report["meta_updates"],
            meta_nonzero=report["meta_nonzero"],
        )
        report["checks"].append(row)
        if (
            t == cfg.steps
            or report["converged"]
            or t % (cfg.check * cfg.checkpoint_every) == 0
        ):
            _save(
                latest,
                dict(
                    report=report,
                    reference=reference,
                    selected=selected,
                    weights={k: v.state_dict() for k, v in models.items()},
                    rules={k: _rule_state(v) for k, v in rules.items()},
                ),
            )
        _save(out / "fit.json", report)
        if progress is not None:
            progress(deepcopy(row))

    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        if not resume:
            check(0)
        for t in range(report["steps"] + 1, cfg.steps + 1):
            if report["converged"]:
                break
            seed_rng(cfg.seed + 2 * t)
            batch = batch_at(t)
            record = dict(step=t, lr=cfg.rate(t))
            for name, model in models.items():
                # Use the same batch and any stochastic masks in both arms.
                seed_rng(cfg.seed + 2 * t + 1)
                loss = loss_fn(model.train(), batch)
                value = loss.item()
                if not math.isfinite(value):
                    raise ArithmeticError(f"Nonfinite CE on {name} at step {t}")
                loss.backward()
                # Never flush a partial meta-block on a cap. Future CE in a
                # resumed run must still get credit for these updates.
                stats = rules[name].step(record["lr"])
                report["cumulative_ce"][name] += value
                record[name] = dict(
                    ce=value, cumulative_ce=report["cumulative_ce"][name], **stats
                )
                if stats["meta_grad"] is not None:
                    g = stats["meta_grad"]
                    report["meta_updates"] += 1
                    report["meta_nonzero"] += int(g > 0)
                    report["meta_grad_max"] = max(report["meta_grad_max"], g)
                if stats["cosine"] is not None:
                    report["min_cosine"] = min(report["min_cosine"], stats["cosine"])
                del loss
            del batch
            report["steps"] = t
            report["history"].append(record)
            if t % cfg.check == 0 or t == cfg.steps:
                check(t)

    for name, model in models.items():
        model.load_state_dict(selected[name])
        model.eval()
        _save(
            out / f"fit_{name}.pt", dict(weights=selected[name], **report["best"][name])
        )
    return models, report
