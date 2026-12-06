"""Train or resume an experiment described by a portable JSON config."""

import argparse
import json
from pathlib import Path

from .config import HistoryTraining
from .train import fit


def run(settings, output, resume=False, commit=lambda: None):
    unknown = settings.keys() - {
        "run",
        "corpus",
        "inputs",
        "training",
        "seed",
        "updates",
    }
    if unknown:
        raise ValueError(f"Unknown experiment keys: {sorted(unknown)}")
    if type(settings.get("updates", 0)) is not int or settings.get("updates", 0) < 0:
        raise ValueError("updates must be a nonnegative integer")
    name = settings["run"]
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("run must be a directory name")
    return fit(
        Path(output) / name,
        settings["corpus"],
        settings.get("updates", 0),
        settings.get("seed", 208155),
        inputs=settings["inputs"],
        training=HistoryTraining(**settings.get("training", {})),
        resume=resume,
        commit=commit,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(run(json.loads(args.config.read_text()), args.output, args.resume))


if __name__ == "__main__":
    main()
