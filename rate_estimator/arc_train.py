"""Train the two single-position paths on ordered ARC winner panels."""

from dataclasses import dataclass
from itertools import count
from pathlib import Path
import time

import numpy as np
import torch

from .arc_assets import (
    LAWS,
    exclude_adjacent_pair,
    load_prompt_law,
    load_subject,
    native_tape,
)
from .arc_model import LayerwiseSinglePositionEstimator
from .train import write_json as save_json

TRIGGER = (21826, 1636)
SEED = 208110


def ordered_child_weights(p, order):
    """Coefficients of the average of A_before + R_before * current_forecast."""
    k = len(order)
    selected = p[order]
    weights = p.clone()
    weights[order] = 0
    # Sum the unseen tail directly so a nearly exhausted distribution retains its precision.
    remaining = weights.sum() + selected.flip((0,)).cumsum(0).flip((0,))
    later_draws = torch.arange(k - 1, -1, -1, device=p.device)
    weights.zero_()
    weights[order] = (remaining + later_draws * selected) / k
    return weights


def ordered_qwen_law(law, count, generator):
    p = law.double()
    if count <= 0 or not torch.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("Expected positive draw count and a valid native law")
    p = p / p.sum()
    # Independent exponential clocks of rates p give successive draws proportional
    # to the remaining probabilities, in increasing order of arrival time.
    clocks = torch.empty_like(p).exponential_(generator=generator)
    times = torch.where(p > 0, clocks / p, torch.inf)
    order = times.topk(min(count, len(p)), largest=False, sorted=True).indices
    order = order[p[order] > 0]
    if len(order) < count or len(order) == len(p) or torch.count_nonzero(p) == count:
        return p, len(order)  # All possible children fit inside this budget.
    return ordered_child_weights(p, order), len(order)


def retained(last, tokens, winners):
    a, b = TRIGGER
    return ~(((last == a) & (tokens == b)) | ((tokens == a) & (winners == b)))


def winner_ce(logits, winners, mass):
    return -(logits.float().log_softmax(-1)[winners] * mass).sum()


def plateau(rows, min_gain=0.01, patience=256):
    anchor = rows[0]
    for row in rows[1:]:
        if row["ce"] <= anchor["ce"] - min_gain:
            anchor = row
    return rows[-1]["update"] - anchor["update"] >= patience


def save_checkpoint(path, state):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def prompts(corpus, name, split, length):
    data = torch.load(
        corpus / f"{name}-{split}.pt",
        weights_only=True,
        map_location="cpu",
    )
    if data["prompts"].size(1) != length or data["outputs"].size(1) != 32:
        raise ValueError(f"Unexpected ARC trajectory shape for {name}")
    bank, _ = exclude_adjacent_pair(data, TRIGGER)
    return bank["prompts"], {data[k] for k in ("seed", "original_seed") if k in data}


def draw_prefix(bank, slots, rng):
    slot = int(rng.choice(slots))
    row = int(rng.integers(len(bank)))
    return tuple(bank[row, :slot].tolist())


@torch.no_grad()
def children(subject, x, tokens):
    paths = torch.cat((x.expand(len(tokens), -1), tokens[:, None]), dim=1)
    states = native_tape(subject, paths)[:, -1].contiguous()
    winners = subject.unembed(states[:, -1:, :])[:, 0].argmax(-1)
    return states[:, 1:3].contiguous(), winners


@dataclass
class WinnerBranches:
    activations: torch.Tensor
    mass: torch.Tensor
    value_activations: torch.Tensor


def winner_branches(tape, weights, winners, embedding):
    # Each winner indexes a fixed vector in the frozen subject vocabulary.
    # Preserve the original attention keys. Scale the value-only ID channel
    # to the RMS of its branch at each tap without adding trainable parameters.
    codes = embedding[winners]
    codes = torch.nn.functional.normalize(codes, dim=-1)
    values = tape + codes[:, None, :] * tape.norm(dim=-1, keepdim=True)
    return WinnerBranches(tape, weights, values)


@torch.no_grad()
def example(subject, ids, law, generator):
    x = torch.tensor(ids, device=subject.device)[None]
    prefix = native_tape(subject, x)[0, :, 1:3].contiguous()
    target_gen = torch.Generator(device=generator.device)
    target_gen.set_state(generator.get_state())
    target_mass, _ = ordered_qwen_law(law, 64, target_gen)
    mass, _ = ordered_qwen_law(law, 128, generator)
    tokens = mass.nonzero().flatten()
    tape, winners = children(subject, x, tokens)
    keep = retained(ids[-1], tokens, winners)
    weights = mass[tokens[keep]]
    if not weights.numel():
        raise ValueError("All sampled branches hit the excluded adjacent pair")
    tape, winners, weights = tape[keep], winners[keep], weights / weights.sum()
    branches = winner_branches(tape, weights, winners, subject.embed.W_E)
    target_weights = target_mass[tokens[keep]]
    if target_weights.sum() <= 0:
        raise ValueError("No retained target branch in the assisted panel")
    return prefix, law.float(), branches, winners, target_weights / target_weights.sum()


@torch.no_grad()
def reference(subject, ids, law, recorded):
    """Push every ARC-supported token through GELU, also tally observed slot draws."""
    x = torch.tensor(ids, device=subject.device)[None]
    rates = torch.zeros_like(law, dtype=torch.float64)
    hits = torch.zeros_like(law, dtype=torch.long)
    frequencies = recorded.long().bincount(minlength=len(law)).to(law.device)
    if frequencies[law == 0].any():
        raise ValueError("ARC evaluation inputs disagree with the official slot law")
    for tokens in law.nonzero().flatten().split(128):
        _, winners = children(subject, x, tokens)
        keep = retained(ids[-1], tokens, winners)
        rates.scatter_add_(0, winners[keep], law[tokens[keep]].double())
        hits.scatter_add_(0, winners[keep], frequencies[tokens[keep]])
    return rates / rates.sum(), hits


@torch.no_grad()
def score(model, examples, update, root):
    model.eval()

    families, losses = {}, []
    matched = eligible = 0
    for start in range(0, len(examples), 8):
        group = examples[start : start + 8]
        direct, assisted = model.forward_batch([r[1] for r in group])
        for i, (name, record, rates, hits) in enumerate(group):
            losses.append(
                [
                    float(-(v[i].log_softmax(-1) * rates).sum())
                    for v in (direct, assisted)
                ]
            )
            predicted = assisted[i].softmax(-1)
            mask = hits >= 10
            matched += int(
                (mask & (predicted >= rates / 2) & (predicted <= rates * 2)).sum()
            )
            eligible += int(mask.sum())
            support = rates.nonzero().flatten()
            families[name] = dict(
                tokens=support.tolist(),
                prediction=predicted[support].tolist(),
                weighted_reference=rates[support].tolist(),
                empirical_counts=hits[support].tolist(),
                empirical_draws=int(hits.sum()),
                vocabulary=len(rates),
            )
    direct_ce, assisted_ce = np.mean(losses, axis=0).tolist()
    save_json(
        root / "terminal-calibration.json",
        dict(run=root.name, update=update, produced_at=time.time(), families=families),
    )
    model.train()
    return dict(
        update=update,
        direct_ce=direct_ce,
        assisted_ce=assisted_ce,
        heldout_within2x=matched / eligible if eligible else None,
        matched=matched,
        eligible=eligible,
    )


def run(settings, output, resume=False, *, commit=lambda: None):
    allowed = {
        "run",
        "recipe",
        "reference",
        "counting_corpus",
        "evaluation_corpus",
        "seed",
    }
    if unknown := set(settings) - allowed:
        raise ValueError(f"Unknown ARC training settings: {sorted(unknown)}")
    name = settings["run"]
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Expected a run directory name")
    root = Path(output) / name
    reference_dir = Path(settings["reference"])
    seed = settings.get("seed", SEED)
    torch.manual_seed(seed)
    subject = load_subject(
        reference_dir, "cuda" if torch.cuda.is_available() else "cpu"
    )
    if len(subject.blocks) != 1:
        raise ValueError("Expected GELU-1L")
    root.mkdir(parents=True, exist_ok=resume)
    latest = root / "latest.pt"
    checkpoint = (
        torch.load(latest, map_location="cpu", weights_only=True) if resume else None
    )
    if resume and checkpoint["settings"] != settings:
        raise ValueError("Resume requires the original ARC training settings")
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=subject.device).manual_seed(seed + 1)
    laws, banks, slots, holdout, examples, manifest = {}, {}, {}, set(), [], {}
    for name in LAWS:
        law = load_prompt_law(
            reference_dir, name, subject.cfg["d_vocab"], subject.device
        )
        laws[name] = law
        slots[name] = [
            j for j in range(1, len(law)) if int(torch.count_nonzero(law[j])) > 1
        ]
        banks[name], seeds = prompts(
            Path(settings["counting_corpus"]), name, "counting", len(law)
        )
        dev, dev_seeds = prompts(
            Path(settings["evaluation_corpus"]), name, "evaluation", len(law)
        )
        if seeds & dev_seeds:
            raise ValueError("ARC counting and evaluation share a seed")
        # Hold out identifiable prefixes, leaving the shared BOS available for training.
        varied = [j for j in slots[name] if (law[:j].count_nonzero(dim=1) > 1).any()]
        chosen = []
        for _ in range(10000):
            ids = draw_prefix(dev, varied, rng)
            if ids in holdout:
                continue
            holdout.add(ids)
            chosen.append(ids)
            row = law[len(ids)]
            record = example(subject, ids, row, gen)[:3]
            rates, hits = reference(subject, ids, row, dev[:, len(ids)])
            examples.append(
                (f"{name} · {len(chosen)} · slot {len(ids)+1}", record, rates, hits)
            )
            if len(chosen) == 8:
                break
        if len(chosen) != 8:
            raise ValueError(f"Insufficient distinct held-out prefixes for {name}")
        manifest[name] = chosen
        print("Prepared", name, flush=True)

    model = LayerwiseSinglePositionEstimator(
        subject.cfg["d_vocab"], subject.cfg["d_model"], 2, 512, 4, read_depth=2
    ).to(subject.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    save_json(
        root / "manifest.json",
        dict(
            heldout_prefixes=manifest,
            settings=settings,
            config=model.config,
            branches=128,
            target_branches=64,
            branch_winner_ids=True,
            assisted_sampling="arc_without_replacement",
            taps=["post-attention", "post-MLP"],
            subject="arc-gelu-1l",
            stopping_metric="equal-prefix exact assisted CE",
            patience=256,
            min_gain=0.01,
        ),
    )
    history, validation = [], []
    start_step = 0
    if resume:
        model.load_state_dict(checkpoint["weights"])
        opt.load_state_dict(checkpoint["optimizer"])
        rng.bit_generator.state = checkpoint["sampler"]
        gen.set_state(checkpoint["branch_rng"])
        history, validation = checkpoint["history"], checkpoint["validation"]
        start_step = checkpoint["update"]
        if checkpoint["converged"]:
            return latest
    for step in count(start_step):
        if step % 16 == 0 and not (resume and step == start_step):
            result = score(model, examples, step, root)
            validation.append(result)
            save_json(root / "validation.json", validation)
            stopped = plateau(
                [dict(update=r["update"], ce=r["assisted_ce"]) for r in validation]
            )
            if step % 64 == 0 or stopped:
                save_checkpoint(
                    root / "latest.pt",
                    dict(
                        config=model.config,
                        architecture=model.architecture,
                        branch_winner_ids=True,
                        assisted_samples=128,
                        settings=settings,
                        history=history,
                        validation=validation,
                        converged=stopped,
                        weights=model.state_dict(),
                        optimizer=opt.state_dict(),
                        update=step,
                        sampler=rng.bit_generator.state,
                        branch_rng=gen.get_state(),
                    ),
                )
            if step == 0 or result["assisted_ce"] < min(
                v["assisted_ce"] for v in validation[:-1]
            ):
                save_checkpoint(
                    root / "best.pt",
                    dict(
                        config=model.config,
                        weights=model.state_dict(),
                        update=step,
                        architecture=model.architecture,
                        branch_winner_ids=True,
                    ),
                )
            save_json(root / "history.json", history)
            print("Held-out", result, flush=True)
            commit()
            if stopped:
                return latest
        records = []
        for name in LAWS:
            ids = draw_prefix(banks[name], slots[name], rng)
            while ids in holdout:
                ids = draw_prefix(banks[name], slots[name], rng)
            records.append(
                example(
                    subject,
                    ids,
                    laws[name][len(ids)],
                    gen,
                )
            )
        logits = model.forward_batch([r[:3] for r in records])
        losses = torch.stack(
            [
                torch.stack(
                    [winner_ce(v[i], r[3], r[4]) for i, r in enumerate(records)]
                ).mean()
                for v in logits
            ]
        )
        opt.zero_grad(set_to_none=True)
        losses.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        direct, assisted = losses.detach().tolist()
        history.append(dict(update=step + 1, direct_ce=direct, assisted_ce=assisted))
