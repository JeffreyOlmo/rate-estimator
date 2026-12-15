"""Command dispatcher. Only the explicit mirror and edit commands launch cloud jobs."""

import argparse
import importlib
import sys

_GAP = "experiments.posteriorbench_gap."
_COMMANDS = {
    "demo": "rate_estimator.demo",
    "assets": "rate_estimator.assets",
    "train": _GAP + "train",
    "checkpoint": _GAP + "checkpoint",
    "score": _GAP + "score",
    "mirror": _GAP + "modal_mirror",
    "edit": "rate_estimator.edit",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=_COMMANDS)
    if len(sys.argv) == 1:
        parser.print_help()
        return
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv = [sys.argv[0] + " " + command, *sys.argv[2:]]
    importlib.import_module(_COMMANDS[command]).main()
