"""Train a byte grid, score five Qwen tokens, or check the published bounds."""

import argparse
import json
import math
from pathlib import Path

from experiments.checkpoint_grid import train
from . import assets, load_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    demo = cmds.add_parser("demo", help="Train and evaluate a small offline CPU grid")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"))
    grid = cmds.add_parser(
        "train",
        parents=[train.parser()],
        add_help=False,
        help="Train a byte grid on your own text or archive",
    )
    grid.set_defaults(command="train")
    for name, help_text in (
        ("checkpoint", "Verify a local estimator and fetch its Qwen vocabulary"),
        ("score", "Score a five-token output under hidden Pile contexts"),
    ):
        sub = cmds.add_parser(name, help=help_text)
        sub.add_argument("--arm", choices=assets.CHECKPOINTS, default="greedy")
        sub.add_argument("--root", type=Path, default=Path("data"))
        if name == "checkpoint":
            sub.add_argument("--verify-only", action="store_true")
        else:
            sub.add_argument("tokens", type=int, nargs=5)
            sub.add_argument("--compare", action="store_true")
            sub.add_argument("--device", default="cpu")
    lookup = cmds.add_parser(
        "lookup", help="Look up a published rate and both archived forecasts offline"
    )
    lookup.add_argument("tokens", type=int, nargs=5)
    setup = cmds.add_parser("assets", help="Prepare pinned Qwen and MATH inputs")
    setup.add_argument("--verify-only", action="store_true")
    cmds.add_parser("bounds", help="Recompute intervals and check both fitted models")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            train.run(
                train.parser().parse_args(
                    [
                        "--out",
                        str(args.out),
                        "--demo",
                        "--directional",
                        "--steps",
                        "8",
                        "--rows",
                        "4",
                        "--width",
                        "64",
                        "--depth",
                        "2",
                        "--probes",
                        "2",
                        "--updates",
                        "5",
                        "--objectives",
                        "ce",
                    ]
                )
            )
        elif args.command == "train":
            train.run(args)
        elif args.command == "checkpoint":
            assets.checkpoint(args.arm, args.root, args.verify_only)
        elif args.command == "assets":
            assets.math_assets(args.verify_only)
        elif args.command == "bounds":
            from .bounds import check

            print(json.dumps(check(), indent=2))
        elif args.command == "lookup":
            from .bounds import compare

            print(
                json.dumps(dict(tokens=args.tokens, **compare(args.tokens)), indent=2)
            )
        elif args.command == "score":
            from .bounds import compare

            net = load_grid(args.arm, args.root, args.device)
            logp = net.log_rates([args.tokens]).item()
            result = dict(
                tokens=args.tokens, arm=args.arm, log_rate=logp, rate=math.exp(logp)
            )
            if args.compare:
                result.update(compare(args.tokens))
            print(json.dumps(result, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
