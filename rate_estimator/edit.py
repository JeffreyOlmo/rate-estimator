"""Run one stage of a rate edit from the repository root."""

import argparse
from importlib import import_module

STAGES = {
    "prefix": (
        "panel",
        "launch",
        "report",
        "launch_rare",
        "rare_report",
        "launch_natural",
        "natural_report",
        "launch_exact",
        "exact_report",
    ),
    "classifier": (
        "panel",
        "train",
        "evaluate",
        "launch",
        "learned",
        "check",
        "figure",
        "launch_wide",
        "check_wide",
    ),
}
PACKAGES = {"prefix": "qwen_rate_edit", "classifier": "pb_classifier_edit"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="experiment", required=True)
    from experiments.qwen_rate_edit.ngram_cli import register

    register(
        sub.add_parser("ngram", help="Fit, import, and check local deterministic edits")
    )
    for experiment, stages in STAGES.items():
        p = sub.add_parser(experiment)
        p.add_argument("stage", choices=stages)
        p.add_argument(
            "--launch",
            action="store_true",
            help="Allow this stage to use paid Modal resources",
        )
    args = parser.parse_args()
    if args.experiment == "ngram":
        return args.ngram_action(args)
    if args.stage.startswith(("panel", "launch")) and not args.launch:
        parser.error("This step runs on Modal. Include --launch to start it.")
    if args.stage in ("train", "evaluate"):
        rates = import_module("experiments.pb_classifier_edit.rates")
        getattr(rates, args.stage)()
        return
    module = import_module(f"experiments.{PACKAGES[args.experiment]}.{args.stage}")
    if args.stage == "check_wide":
        module.main(["all"])
    elif args.stage == "learned":
        module.train()
        module.evaluate()
    else:
        getattr(
            module, {"report": "summarize", "check": "report"}.get(args.stage, "main")
        )()
