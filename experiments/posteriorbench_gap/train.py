"""One-prompt PosteriorBench training. Checkpoint selection uses dev only."""

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import torch

from .model import DEFAULT_MASK_MODE, MASK_MODES, Config, Estimator, backward_and_clip, masks
from .prepare import SPLITS, bank_digest, check_bank, valid


def check_prefix_states(tokens, idx, tape):
    """Each sampled input pair identifies one replay key, and each key one pair."""
    by_input, by_key, first = {}, {}, {}
    for pair, key in zip(tokens[:, :2].tolist(), idx.tolist(), strict=True):
        x = tuple(pair)
        if by_input.setdefault(x, key) != key or by_key.setdefault(key, x) != x:
            raise ValueError("Inconsistent replay key for sampled input")
    for (x1, _), key in by_input.items():
        other = first.setdefault(x1, key)
        if other != key and not torch.equal(tape[key, :, 0], tape[other, :, 0]):
            raise ValueError("First native state depends on the hidden second token")


def load_bank(path):
    bank = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    meta = bank["meta"]
    tokens, parts = bank["tokens"], bank["splits"]
    n, m = meta["n"], meta["m"]
    sampled = meta.get("task") == "sampled50"
    if (
        tokens.ndim != 2
        or tokens.dtype != torch.long
        or any(
            p.dtype != torch.long or p.ndim != 2 or p.shape[1] != 2
            for p in parts.values()
        )
        or bank["tape"].ndim != 4
        or not torch.isfinite(bank["tape"]).all()
        or tokens.shape[1] != n + m
        or (not sampled and bank["tape"].shape[::2] != tokens.shape)
        or tokens.min() < 0
        or tokens.max() >= meta["vocab"]
    ):
        raise ValueError("Inconsistent replay shapes")
    if sampled:
        idx = bank["prefix_index"]
        if (
            (n, m) != (2, 48)
            or bank["tape"].size(2) != n
            or idx.dtype != torch.long
            or idx.shape != (len(tokens),)
            or idx.min() < 0
            or idx.max() >= len(bank["tape"])
            or meta["counts"] != {k: len(v) for k, v in parts.items()}
        ):
            raise ValueError("Malformed sampled-response bank")
    elif len(torch.unique(tokens[:, :n], dim=0)) != len(tokens):
        raise ValueError("Each input must have one deterministic continuation")
    rows = torch.cat([parts[p] for p in SPLITS])
    if sampled:
        # Repeated token sequences are legitimate. Reusing their occurrence
        # indices silently changes multiplicities and can cross split boundaries.
        if not torch.equal(rows[:, 1].sort().values, torch.arange(len(tokens))):
            raise ValueError("Sampled occurrence keys must partition the bank")
        check_prefix_states(tokens, idx, bank["tape"])
    if (
        len(rows[:, 0].unique()) != len(rows)
        or rows[:, 1].min() < 0
        or rows[:, 1].max() >= len(tokens)
        or not all(valid((*meta["prompt"], *x)) for x in tokens.tolist())
    ):
        raise ValueError(
            "Overlapping row IDs, invalid keys or an unfiltered trajectory"
        )
    return bank


@torch.no_grad()
def validation(model, bank, index):
    """All dev draws, reduced by identical token paths. Never read the test outcomes."""
    device = next(model.parameters()).device
    n = model.cfg.inputs
    if bank["meta"].get("task") == "sampled50":
        from .sampled_eval import validation_panel

        return validation_panel(model, bank["tokens"][index])
    key, mass = index.unique(return_counts=True)
    mass = mass.double() / mass.sum()
    outputs = bank["tokens"][key, n:]
    logp = torch.cat([model.log_rates(y.to(device)).cpu() for y in outputs.split(64)])
    return float(-(mass * logp[:, -1]).sum() / outputs.shape[1])


def fit_settings(settings):
    """Fields that must agree even when the winning checkpoint was inherited."""
    values = dict(width=64, warmup=0, mirror_native=False, normalize_exchange=False)
    values.update(settings)
    for k in ("steps", "interval", "resumed_from", "inherited_through"):
        values.pop(k, None)
    return values


def carry_history(previous, resume_from, out, bank, cfg, settings):
    """Keep the full dev competition and rate series in a fresh continuation."""
    folder = Path(resume_from).parent
    history = [
        json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()
    ]
    rates = json.loads((folder / "dashboard_rates.json").read_text())
    steps = [row["step"] for row in history]
    best = min(history, key=lambda row: row["dev_output_nats"])
    saved = torch.load(
        folder / "best.pt", weights_only=True, map_location="cpu", mmap=True
    )
    check_bank(bank, saved)
    if (
        Config.from_checkpoint(saved["config"]) != cfg
        or fit_settings(saved["settings"]) != fit_settings(settings)
        or steps != sorted(set(steps))
        or steps[-1] != previous
        or best["step"] != saved["step"]
        or rates["best"] != best["step"]
        or any(list(map(int, rates[s]["scores"])) != steps for s in ("dev", "test"))
    ):
        raise ValueError("Previous checkpoint, logs and rates disagree")
    # Publish the rates last so that the dashboard always has a complete log.
    for name in ("best.pt", "history.jsonl", "dashboard_rates.json"):
        tmp = out / (name + ".tmp")
        shutil.copyfile(folder / name, tmp)
        tmp.replace(out / name)
    return best["dev_output_nats"], best["step"], history[-1]["seconds"]


def fit(
    bank,
    out,
    steps,
    batch,
    lr,
    depth,
    seed,
    mode,
    no_native,
    device,
    interval,
    resume_from=None,
    width=64,
    mirror_native=None,
    warmup=0,
    inherit_history=False,
    normalize_exchange=None,
    on_checkpoint=None,
):
    if min(steps, batch, interval) < 1 or warmup < 0:
        raise ValueError("Positive steps, batch and validation interval required")
    torch.manual_seed(seed)
    train = bank["splits"]["train"][:, 1]
    discovery = bank["splits"]["discovery"][:, 1]
    dev = bank["splits"]["dev"][:, 1]
    meta = bank["meta"]
    n, m = meta["n"], meta["m"]
    sampled = meta.get("task") == "sampled50"
    digest = bank_digest(bank)
    if inherit_history and (not sampled or resume_from is None):
        raise ValueError("Inheriting history requires a sampled50 resume checkpoint")
    if sampled:
        from .sampled import gather
        from .sampled_eval import publish
    if resume_from is not None:
        saved = torch.load(
            resume_from, map_location="cpu", weights_only=True, mmap=True
        )
        if saved["settings"].get("warmup", 0) != warmup:
            raise ValueError("Checkpoint differs in learning rate warmup")
        prior_cfg = Config.from_checkpoint(saved["config"])
        if normalize_exchange is None:
            normalize_exchange = prior_cfg.normalize_exchange
        elif normalize_exchange != prior_cfg.normalize_exchange:
            raise ValueError("Checkpoint differs in exchange normalization")
        if mirror_native is None:
            mirror_native = prior_cfg.mirror_native
        elif mirror_native != prior_cfg.mirror_native:
            raise ValueError("Checkpoint differs in mirrored native attention")
        if prior_cfg.width != width:
            raise ValueError("Checkpoint differs in width")
    tape = bank["tape"]
    cfg = Config(
        n,
        m,
        meta["vocab"],
        tape.shape[-1],
        tape.shape[1],
        width=width,
        depth=depth or tape.shape[1],
        read_native=not no_native,
        mirror_native=mirror_native,
        normalize_exchange=bool(normalize_exchange),
    )
    model = Estimator(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    # Separate streams keep occurrences matched when comparing mask policies.
    draw = torch.Generator().manual_seed(seed + 1)
    mg = torch.Generator().manual_seed(seed + 2)
    start = time.monotonic()
    settings = dict(
        steps=steps,
        batch=batch,
        lr=lr,
        warmup=warmup,
        seed=seed,
        mode=mode,
        interval=interval,
        width=cfg.width,
        depth=cfg.depth,
        native=cfg.read_native,
        mirror_native=cfg.mirror_native,
        normalize_exchange=cfg.normalize_exchange,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    previous = 0
    if sampled:
        settings.update(task="sampled50", dev_factors_per_row=2)
    if resume_from is not None:
        for key in ("batch", "lr", "seed", "mode", "depth", "native"):
            if settings[key] != saved["settings"][key]:
                raise ValueError(f"Checkpoint differs in {key}")
        previous = saved["step"]
        check_bank(bank, saved)
        if prior_cfg != cfg or previous >= steps:
            raise ValueError("Need the same bank and more total steps")
        model.load_state_dict(saved["weights"])
        opt.load_state_dict(saved["optimizer"])
        draw.set_state(saved["draw"])
        mg.set_state(saved["masks"])
        settings["resumed_from"] = str(resume_from)
        if inherit_history:
            settings["inherited_through"] = previous
        del saved
    out.mkdir(exist_ok=False, parents=True)
    (out / "settings.json").write_text(
        json.dumps(dict(settings=settings, meta=meta), indent=2) + "\n"
    )
    best = float("inf")
    best_step = 0
    if inherit_history:
        best, best_step, elapsed = carry_history(
            previous, resume_from, out, bank, cfg, settings
        )
        start = time.monotonic() - elapsed
    losses = []
    norms = []
    for step in range(previous + 1, steps + 1):
        model.train()
        if warmup:
            for group in opt.param_groups:
                group["lr"] = lr * min(1.0, step / warmup)
        key = train[torch.randint(len(train), (batch,), generator=draw)]
        history = discovery[torch.randint(len(discovery), (batch, 2), generator=draw)]
        peers = bank["tokens"][history, :n].flatten(1).to(device)
        hidden = masks(cfg, batch, mg, mode=mode).to(device)
        # Never pass a discovery outcome or a held-out target as context.
        opt.zero_grad(set_to_none=True)
        if no_native or (sampled and mode == "scoring"):
            native = None
        elif sampled:
            native = gather(bank, key, hidden.cpu())
        else:
            native = tape[key]
        try:
            loss, norm = backward_and_clip(
                model, bank["tokens"][key].to(device), hidden,
                None if native is None else native.to(device), peers,
            )
        except RuntimeError as error:
            invalid = [
                name
                for name, param in model.named_parameters()
                if param.grad is not None and not torch.isfinite(param.grad).all()
            ]
            raise RuntimeError(
                f"Step {step}, invalid gradients {invalid[:6]}"
            ) from error
        norms.append(norm.detach())
        opt.step()
        losses.append(loss.detach())
        if (
            (step == previous + 1 and not inherit_history)
            or step % interval == 0
            or step == steps
        ):
            nll = validation(model.eval(), bank, dev)
            if not math.isfinite(nll):
                raise ArithmeticError(f"Non-finite validation loss at step {step}")
            log = dict(
                step=step,
                lr=opt.param_groups[0]["lr"],
                max_grad_norm=float(torch.stack(norms).max()),
                train_nats=float(torch.stack(losses).mean()),
                dev_output_nats=nll,
                seconds=round(time.monotonic() - start, 2),
            )
            losses.clear()
            norms.clear()
            if nll < best:
                best = nll
                best_step = step
                temp = out / "best.tmp"
                torch.save(
                    dict(
                        **model.snapshot(),
                        meta=meta,
                        bank_digest=digest,
                        step=step,
                        settings=settings,
                    ),
                    temp,
                )
                temp.replace(out / "best.pt")
            if on_checkpoint is not None or step == steps or step % 256 == 0:
                temp = out / "last.tmp"
                torch.save(
                    dict(
                        **model.snapshot(),
                        meta=meta,
                        bank_digest=digest,
                        step=step,
                        settings=settings,
                        optimizer=opt.state_dict(),
                        draw=draw.get_state(),
                        masks=mg.get_state(),
                    ),
                    temp,
                )
                temp.replace(out / "last.pt")
            with (out / "history.jsonl").open("a") as file:
                file.write(json.dumps(log, allow_nan=False) + "\n")
            print(log, flush=True)
            if sampled:
                publish(model, bank, out, step, best_step)
            if on_checkpoint is not None:
                on_checkpoint(out, step, best_step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--interval", type=int, default=64)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--width", type=int, default=64, help="Hidden width of each of the two stacks"
    )
    p.add_argument(
        "--depth", type=int, default=None, help="Default: every post-block activation"
    )
    p.add_argument("--seed", type=int, default=6157)
    p.add_argument("--lr", type=float, default=0.0006)
    p.add_argument(
        "--warmup", type=int, default=0, help="Linear learning rate warmup in updates"
    )
    p.add_argument(
        "--mode",
        choices=MASK_MODES,
        help="Uniform random subsets by default. Resumes inherit the saved mask policy.",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--normalize-exchange",
        action=argparse.BooleanOptionalAction,
        help="Normalize the sending stack before each cross-attention key and value "
        "projection. Off for historical runs. Resumes inherit the saved setting.",
    )
    native = p.add_mutually_exclusive_group()
    native.add_argument(
        "--no-native", action="store_true", help="Disable both native reads"
    )
    native.add_argument(
        "--mirror-native",
        action=argparse.BooleanOptionalAction,
        help="Read the safe prefix in both stacks (default for new fits). "
        "Use --no-mirror-native for the original forward-only layout. "
        "Resumes inherit the checkpoint layout.",
    )
    p.add_argument(
        "--inherit-history",
        action="store_true",
        help="Carry prior sampled50 dev selection and dashboard snapshots across resume",
    )
    p.add_argument(
        "--resume-from",
        type=Path,
        help="last.pt from a previous stage, with a fresh --out",
    )
    args = vars(p.parse_args())
    torch.set_num_threads(1)
    if args["mode"] is None:
        args["mode"] = DEFAULT_MASK_MODE
        if args["resume_from"] is not None:
            args["mode"] = torch.load(
                args["resume_from"], map_location="cpu", weights_only=True, mmap=True
            )["settings"]["mode"]
    path = args["bank"]
    args["bank"] = load_bank(path)
    if (
        args["bank"]["meta"].get("task") == "sampled50"
        and args["mode"] != "scoring"
        and not args["no_native"]
    ):
        from .sampled import attach

        attach(
            args["bank"],
            path.parent,
            args["mode"],
            args["steps"],
            args["batch"],
            args["seed"],
        )
    fit(**args)


if __name__ == "__main__":
    main()
