"""Train matched history and time-only estimators on a byte language model trajectory."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

from experiments.checkpoint_joint.data import SOURCE
from experiments.rare_arc.subject import dump, safe_paths
from .evaluate import evaluate, held_out
from .model import Config, Estimator, ReconstructedEstimator, OBJECTIVES, loss
from .subject import SubjectConfig, Trajectory, corpus


def restore(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    args = (
        SubjectConfig(**state["subject"]),
        Config(
            **(
                {"query_activations": "tap_read.query.weight" in state["model"]}
                | state["config"]
            )
        ),
    )
    if "sgd_heads" in state["model"]:
        net = ReconstructedEstimator(*args, heads=state["model"]["sgd_heads"])
    else:
        net = Estimator(*args)
    net.load_state_dict(state["model"])
    return net.to(device).eval(), state["objective"], state["control"]


def run(args, publish=None):
    reconstruct = getattr(args, "reconstruct", False)
    if reconstruct:
        args.directional = True
        args.objectives = ["cumulative"]
    if not 0 < args.rare_cutoff < 1 or args.lr <= 0 or args.subject_lr <= 0:
        raise ValueError("Expected positive rates and a rare cutoff in (0,1)")
    if min(args.updates, args.probes, args.eval_batch, args.threads) < 1:
        raise ValueError("Positive training and evaluation sizes required")
    if not 3 <= args.rows <= args.steps + 1:
        raise ValueError("Expected 3..steps+1 rows")
    if len(set(args.arms)) != len(args.arms) or len(set(args.objectives)) != len(
        args.objectives
    ):
        raise ValueError("Repeated arm or objective")
    torch.set_num_threads(args.threads)
    cfg = Config(
        width=args.width,
        depth=args.depth,
        directional=args.directional,
        query_activations=getattr(args, "query_activations", False),
    )
    native = SubjectConfig(lr=args.subject_lr)
    if args.archive:
        bank = torch.load(args.archive, weights_only=True, map_location="cpu")
        if bank["config"] != asdict(native) or any(
            len(bank[k]) != args.steps + 1 for k in ("text", "features", "states")
        ):
            raise ValueError(
                "Archive does not match the requested subject or step count"
            )
        windows = bank["text"][1:]
        if not safe_paths(windows).all():
            raise ValueError("Excluded training trajectory")
        subject = Trajectory(native, bank["text"], bank["features"], bank["states"])
    else:
        if args.demo or args.text:
            raw = (
                b"The red kite turns in the wind. A blue kite follows it over the hill. "
                * 4
                if args.demo
                else args.text.read_bytes()
            )
            needed = args.steps * (native.block + 1)
            if len(raw) < needed:
                raise ValueError(
                    f"Need at least {needed} input bytes for {args.steps} steps"
                )
            windows = torch.tensor(list(raw[:needed])).reshape(
                args.steps, native.block + 1
            )
        else:
            if not args.source and not (SOURCE / "corpus.pt").is_file():
                raise ValueError(
                    "Supply --text FILE, --archive FILE or --source DIR, or try rate-estimator demo"
                )
            windows = corpus(args.steps, args.source or SOURCE)
        subject = Trajectory.train(native, windows, args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        subject=asdict(native),
        config=asdict(cfg),
        torch=str(torch.__version__),
        corpus_sha256=hashlib.sha256(windows.byte().numpy().tobytes()).hexdigest(),
    )
    dump(out / "config.json", settings)
    torch.save(
        dict(
            config=asdict(native),
            states=subject.states,
            text=subject.records.text,
            features=subject.records.features,
        ),
        out / "subject.pt",
    )
    arms = {}
    for mode in args.objectives:
        for variant in args.arms:
            torch.manual_seed(args.seed + 1)
            model = (
                ReconstructedEstimator(native, cfg, subject.records)
                if reconstruct
                else Estimator(native, cfg)
            ).to(args.device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
            arms[f"{mode}_{variant}"] = model, opt, mode, variant == "step"
    seen = set()
    with (out / "loss.jsonl").open("x") as log:
        for update in range(1, args.updates + 1):
            # A single freshly sampled grid and one optimizer step per variant.
            grid = subject.sample(
                args.rows, args.seed + 1 + update, directional=cfg.directional
            )
            seen.update(map(tuple, grid.paths[:, :-1].tolist()))
            inputs = grid.inputs(
                args.device,
                subject
                if cfg.query_activations and (reconstruct or "history" in args.arms)
                else None,
                initial_only=reconstruct,
            )
            row = dict(update=update, steps=grid.steps.tolist())
            for name, (model, opt, mode, control) in arms.items():
                opt.zero_grad(set_to_none=True)
                objective = loss(model(*inputs, control=control), grid, mode)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                row[name] = objective.item()
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if update in (1, args.updates) or update % 16 == 0:
                log.flush()
                print({k: v for k, v in row.items() if k != "steps"}, flush=True)
                if publish:
                    publish()
    for name, (model, _, mode, control) in arms.items():
        torch.save(
            dict(
                config=asdict(cfg),
                subject=asdict(native),
                objective=mode,
                control=control,
                model=model.state_dict(),
            ),
            out / f"{name}.pt",
        )
    if publish:
        publish()
    eval_seed = args.seed + args.updates + 100
    prefixes = held_out(subject, seen, args.probes, eval_seed)
    results = {}
    for name, (model, _, mode, control) in arms.items():
        report, events = evaluate(
            model,
            mode,
            control,
            subject,
            prefixes,
            args.rows,
            eval_seed + 1,
            args.device,
            args.eval_batch,
            args.rare_cutoff,
        )
        torch.save(events, out / f"{name}.events.pt")
        results[name] = report
        dump(out / "metrics.json", results)
        if publish:
            publish()
        print(name, report["all"], flush=True)
    return results


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="New output directory")
    inputs = cli.add_mutually_exclusive_group()
    inputs.add_argument(
        "--source", type=Path, help="Original corpus.pt and corpus.json directory"
    )
    inputs.add_argument(
        "--demo", action="store_true", help="Use short built-in text (up to 8 steps)"
    )
    inputs.add_argument(
        "--text", type=Path, help="Raw text file with 33 bytes per subject step"
    )
    inputs.add_argument(
        "--archive", type=Path, help="Reuse a previous grid run's subject.pt exactly"
    )
    cli.add_argument(
        "--objectives", nargs="+", choices=OBJECTIVES, default=list(OBJECTIVES)
    )
    cli.add_argument(
        "--arms", nargs="+", choices=("history", "step"), default=["history", "step"]
    )
    cli.add_argument("--device", default="cpu")
    cli.add_argument(
        "--directional",
        action="store_true",
        help="Independent visible spans and directional streams",
    )
    cli.add_argument(
        "--query-activations",
        action="store_true",
        help="Opt into the earlier query-activation control",
    )
    cli.add_argument(
        "--reconstruct",
        action="store_true",
        help="Use the cumulative objective and SGD vocabulary head",
    )
    for name, default in dict(
        steps=128,
        rows=8,
        width=256,
        depth=6,
        updates=512,
        lr=0.0003,
        subject_lr=0.05,
        probes=8,
        rare_cutoff=1e-11,
        eval_batch=4,
        threads=2,
        seed=1751,
    ).items():
        cli.add_argument(
            "--" + name.replace("_", "-"), default=default, type=type(default)
        )
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
