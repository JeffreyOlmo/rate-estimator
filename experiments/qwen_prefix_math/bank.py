"""A chronological bank of Qwen fine-tuning records and causal continuation samples."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import torch

from experiments.rare_arc.qwen import native
from .data import PROBLEMS_SHA
from .subject import Subject, Batch
from .prompts import build, CUE, CHOICES


@dataclass(frozen=True)
class Bank:
    seed: int = 7616
    prefix: int = 1024
    reasoning: int = 256
    updates: int = 32
    per_step: int = 48
    validation: int = 8
    train: int = 4
    repeats: int = 2
    rank: int = 16
    lr: float = 0.001


def load_inputs(cfg):
    data = Path("/data/math/problems.jsonl")
    tokenizer = Path("/data/qwen/tokenizer.json")
    if native.sha(data) != PROBLEMS_SHA:
        raise ValueError("Unrecognized problem set")
    parts = build(data, tokenizer, cfg.prefix)
    for rows in parts.values():
        if not native.safe(rows["x"]).all():
            raise ValueError("Rejected prefix")
    return parts


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()}


def subset(b, idx):
    return Batch(
        b.ids[idx],
        b.reasoning[idx],
        b.actions[idx],
        b.answer_logits[idx],
        b.hidden[idx],
        b.cue,
        b.choices,
    )


def record_step(model, optimizer, examples, cfg):
    """Use only subject-sampled tokens. The forced answer cue receives no loss."""
    if not native.safe(examples.ids).all():
        raise ValueError("Unsafe subject training trajectory")
    h = examples.hidden.detach()
    with torch.no_grad():
        before = model.adapt(h)
    optimizer.zero_grad(set_to_none=True)
    scores = model.replay(examples)
    native_ce = -scores[:, :-1].mean()
    choice_ce = -scores[:, -1].mean()
    loss = 0.9 * native_ce + 0.1 * choice_ce
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.adapter.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    live = model.adapt(h)
    # The backbone is frozen; replay from these immutable hidden states is exact.
    delta = (live - before).detach()
    tangent = torch.autograd.grad(
        live.square().mean(), tuple(model.adapter.parameters())
    )
    jac = torch.cat([v.flatten() for v in tangent]).norm()
    if not (
        torch.isfinite(jac)
        and jac > 0
        and torch.isfinite(delta).all()
        and delta.abs().max() > 0
    ):
        raise ArithmeticError(
            "Live post-update record failed its gradient or change check"
        )
    record = dict(
        ids=examples.ids.cpu(), base=h.cpu(), pre=before.cpu(), post=live.detach().cpu()
    )
    return record, dict(
        native_ce=float(native_ce.detach()),
        action_ce=float(choice_ce.detach()),
        grad=float(norm),
        change_rms=float(delta.square().mean().sqrt()),
        record_grad=float(jac),
    )


def packet(batch, idx):
    # Private query trajectories for targets only. Never store any subject query states.
    return dict(
        ids=batch.ids[idx].cpu(),
        actions=batch.actions[idx].cpu(),
        diagnostic_probs=batch.answer_logits[idx].softmax(-1).cpu(),
    )


def run(out, progress, cfg=Bank()):
    start = time.monotonic()
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    progress(dict(stage="loading"))
    parts = load_inputs(cfg)
    offline = parts["offline"]["x"]
    valid = parts["valid"]["x"]
    if cfg.train * cfg.updates + cfg.per_step * cfg.updates > len(
        offline
    ) or cfg.validation * cfg.updates > len(valid):
        raise ValueError("Insufficient unique prompts")
    model = Subject.load(rank=cfg.rank)
    data = dict(
        config=asdict(cfg),
        choices=CHOICES,
        cue=CUE,
        seed=cfg.seed,
        initial=cpu_state(model),
        records=[],
        queries=[],
        validation=[],
        versions=[],
    )
    opt = torch.optim.AdamW(model.adapter.parameters(), lr=cfg.lr, weight_decay=0.01)
    rng = torch.Generator(device="cuda").manual_seed(cfg.seed + 1)
    order = torch.randperm(
        len(offline), generator=torch.Generator().manual_seed(cfg.seed + 2)
    )
    u = cfg.updates * cfg.train
    update = offline[order[:u]].reshape(cfg.updates, cfg.train, -1)
    queries = offline[order[u : u + cfg.updates * cfg.per_step]].reshape(
        cfg.updates, cfg.per_step, -1
    )
    valid = valid[: cfg.updates * cfg.validation].reshape(
        cfg.updates, cfg.validation, -1
    )
    assert len(
        torch.cat(
            [update.flatten(0, 1), queries.flatten(0, 1), valid.flatten(0, 1)]
        ).unique(dim=0)
    ) == cfg.updates * (cfg.train + cfg.per_step + cfg.validation)
    progress(dict(stage="sampling", step=0))
    ft = model.generate(update[0].cuda(), cfg.reasoning, rng, CUE, CHOICES)
    metrics = []
    for t in range(cfg.updates):
        record, diag = record_step(model, opt, ft, cfg)
        data["records"].append(record)
        data["versions"].append(cpu_state(model))
        # All labels use the model AFTER the current update. The next disjoint
        # update is sampled at the same checkpoint to share the decoding pass.
        group = [queries[t], valid[t]]
        if t + 1 < cfg.updates:
            group.append(update[t + 1])
        paths = model.generate(
            torch.cat(group).cuda(),
            cfg.reasoning,
            rng,
            CUE,
            CHOICES,
            repeats=cfg.repeats,
        )
        if (
            not torch.isfinite(paths.answer_logits).all()
            or not torch.isfinite(paths.hidden).all()
        ):
            raise ArithmeticError("Non-finite continuation")
        n = cfg.per_step * cfg.repeats
        m = n + cfg.validation * cfg.repeats
        data["queries"].append(packet(paths, slice(0, n)))
        data["validation"].append(packet(paths, slice(n, m)))
        if t + 1 < cfg.updates:
            ft = subset(paths, slice(m, None, cfg.repeats))
        row = dict(
            stage="sampling",
            step=t + 1,
            seconds=time.monotonic() - start,
            vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
            action_counts=paths.actions[:m].bincount(minlength=4).tolist(),
            eos_in_scratch=float((paths.reasoning == 248046).any(-1).float().mean()),
            **diag,
        )
        del paths
        metrics.append(row)
        progress(row)
    data["final"] = cpu_state(model)
    native.save(out / "bank.pt", data)
    native.write(
        out / "bank.json",
        dict(
            config=asdict(cfg),
            metrics=metrics,
            model="Qwen3.5-0.8B",
            shard_sha256=json.loads(native.INPUTS.read_text())["qwen/" + native.SHARD],
            token_counts={k: len(v["x"]) for k, v in parts.items()},
            elapsed=time.monotonic() - start,
        ),
    )
    return dict(stage="bank_done", steps=cfg.updates)
