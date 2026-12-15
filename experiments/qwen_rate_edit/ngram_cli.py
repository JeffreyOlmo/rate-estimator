"""Fit, convert and check fixed-history n-gram edits. Only fit --case --launch uses Modal."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .ngram import fit_ngram, measure_ngram, NgramEdit
from .ngram_qwen import CASES, fit_case, from_experiment, histories, load_qwen


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(13, 8)
        self.proj = nn.Linear(8, 13, bias=False)
        self.proj.weight = self.embedding.weight

    def get_output_embeddings(self):
        return self.proj

    def forward(self, input_ids, use_cache=False):
        h = self.embedding(input_ids).cumsum(1).tanh()
        return SimpleNamespace(logits=self.proj(h))


def demo():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = _Tiny().eval()
    return model, dict(
        histories=[[1, 2], [3], [4, 5], [5, 6]],
        weights=[1, 2, 3, 1],
        prefix=[7],
        endings=[8, 9, 10],
        factors=[1.5, 0.7],
    )


def _data_flags(parser):
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("RATE_DATA", "data")),
        help="Pinned Qwen asset root",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Local Transformers causal LM directory for custom histories",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Batch size for custom fits or checks"
    )


def register(parser):
    actions = parser.add_subparsers(required=True, dest="action")
    sample = actions.add_parser(
        "demo", help="Fit and verify a CPU example with tied weights"
    )
    fit = actions.add_parser("fit", help="Fit from a case or custom JSON")
    group = fit.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--case", choices=CASES, help="Use the original 15-prompt training law"
    )
    group.add_argument(
        "--spec",
        type=Path,
        help="JSON containing input histories, event tokens and factors",
    )
    fit.add_argument(
        "--factors",
        nargs=2,
        type=float,
        metavar=("FIRST", "SECOND"),
        help="Override the two target multipliers",
    )
    fit.add_argument(
        "--launch",
        action="store_true",
        help="Run one paid H100 fit for a preset case on Modal",
    )
    convert = actions.add_parser(
        "convert", help="Convert an archived result folder without loading a model"
    )
    convert.add_argument("folder", type=Path)
    for sub in [fit, convert]:
        sub.add_argument(
            "--arm",
            choices=["output", "joint"],
            default="output",
            help="Joint adds the final MLP for the four Qwen cases",
        )
    for sub in [sample, fit, convert]:
        sub.add_argument(
            "--out", type=Path, required=True, help="A new .safetensors file"
        )
    check = actions.add_parser(
        "check", help="Replay the original and patched model on the same histories"
    )
    check.add_argument("patch", type=Path)
    group = check.add_mutually_exclusive_group()
    group.add_argument(
        "--histories",
        type=Path,
        help="JSON with histories and optional weights, including a fit spec",
    )
    group.add_argument(
        "--split",
        choices=["train", "test"],
        help="Pinned Qwen split for a preset, default test",
    )
    for sub in (fit, check):
        _data_flags(sub)
    parser.set_defaults(ngram_action=run)


def _model(args):
    if args.model is None:
        return load_qwen(args.data, args.device)
    from transformers import AutoModelForCausalLM

    return (
        AutoModelForCausalLM.from_pretrained(
            str(args.model),
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
        )
        .to(args.device)
        .eval()
    )


def _read(path, args):
    doc = json.loads(path.read_text())
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("histories"), list)
        or not doc["histories"]
    ):
        raise ValueError("Expected a JSON object with nonempty histories")
    if "events" in doc or any(isinstance(x, str) for x in doc["histories"]):
        if args.model is None:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(args.data / "qwen/tokenizer.json"))

            def encode(text):
                return tok.encode(text, add_special_tokens=False).ids
        else:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(
                str(args.model), local_files_only=True, trust_remote_code=False
            )

            def encode(text):
                return tok.encode(text, add_special_tokens=False)

        doc["histories"] = [
            encode(r) if isinstance(r, str) else r for r in doc["histories"]
        ]
        if "events" in doc:
            events = doc.pop("events")
            if (
                "prefix" in doc
                or "endings" in doc
                or not isinstance(events, list)
                or len(events) != 3
                or not all(isinstance(s, str) for s in events)
            ):
                raise ValueError("Use three event strings or prefix and endings IDs")
            encoded = [encode(s) for s in events]
            if len(encoded[0]) < 2 or any(e[:-1] != encoded[0][:-1] for e in encoded):
                raise ValueError(
                    "Events must share all tokens except a single final token. Check leading spaces."
                )
            doc.update(prefix=encoded[0][:-1], endings=[e[-1] for e in encoded])
    return doc


def _replay(model, patch, rows, weights, batch):
    def measure():
        return measure_ngram(
            model,
            rows,
            prefix=patch.info["prefix"],
            endings=patch.info["endings"],
            weights=weights,
            batch_size=batch,
        )

    before = measure()
    with patch.applied(model):
        after = measure()
    return dict(
        histories=len(rows),
        before=before,
        after=after,
        ratios=[y / x for x, y in zip(before, after)],
    )


def run(args):
    if hasattr(args, "out") and args.out.exists():
        raise FileExistsError(args.out)
    replay = None
    if args.action == "demo":
        model, spec = demo()
        patch = fit_ngram(model, **spec)
        patch.info["demo"] = True
        replay = _replay(model, patch, spec["histories"], spec["weights"], 8)
    elif args.action == "convert":
        patch = from_experiment(args.folder, args.arm)
    elif args.action == "fit":
        if args.case:
            if args.model is not None:
                raise ValueError(
                    "The four presets require the pinned Qwen model. Use --spec for custom models."
                )
            if args.launch:
                from .ngram_modal import launch

                patch = launch(
                    args.case, data=args.data, arm=args.arm, factors=args.factors
                )
            else:
                patch = fit_case(
                    args.case,
                    data=args.data,
                    device=args.device,
                    arm=args.arm,
                    factors=args.factors,
                )
        else:
            if args.launch:
                raise ValueError("Only preset cases support --launch")
            if args.arm != "output":
                raise ValueError("Custom events use the output projection only")
            spec = _read(args.spec, args)
            if args.factors is not None:
                spec["factors"] = args.factors
            required = {"histories", "prefix", "endings", "factors"}
            if not required <= spec.keys() or set(spec) - required - {"weights"}:
                raise ValueError(
                    "Provide histories, events or prefix and endings, factors, and optional weights"
                )
            model = _model(args)
            patch = fit_ngram(model, batch_size=args.batch_size, **spec)
            replay = _replay(
                model, patch, spec["histories"], spec.get("weights"), args.batch_size
            )
    else:
        patch = NgramEdit.load(args.patch)
        case = patch.info.get("case")
        if args.split and not case:
            raise ValueError("--split requires a preset")
        if args.model and (case or patch.info.get("demo")):
            raise ValueError("Preset and demo patches require their original models")
        if patch.info.get("demo"):
            model, doc = demo()
        else:
            if not case and not args.histories:
                raise ValueError("Custom patches require --histories FILE")
            model = _model(args)
        if args.histories:
            doc = _read(args.histories, args)
        elif case:
            rows, weights = histories(args.data, case, args.split or "test")
            doc = dict(histories=rows, weights=weights)
        replay = _replay(
            model, patch, doc["histories"], doc.get("weights"), args.batch_size
        )

    result = dict(
        arm=patch.info["arm"],
        prefix=patch.info["prefix"],
        endings=patch.info["endings"],
        order=["first", "second", "control", "prefix"],
        training_base=patch.info["base"],
        training_target=patch.info["target"],
    )
    if replay:
        result["replay"] = replay
    if args.action in ("fit", "demo"):
        result["fit"] = patch.info["training"][-1]
        if replay:
            error = (
                (
                    torch.tensor(replay["after"], dtype=torch.float64)
                    / torch.tensor(patch.info["target"], dtype=torch.float64)
                )
                .log()
                .abs()
                .max()
            )
            if not error < 5e-5:
                raise ArithmeticError(
                    f"End-to-end rate check failed, max log error {float(error):.3g}"
                )
    if hasattr(args, "out"):
        patch.save(args.out)
        result["saved"] = str(args.out)
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    register(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
