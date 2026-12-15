"""Restart the interrupted first 64-mask pass in place, preserving its handoff."""

import argparse
import json
from pathlib import Path

import modal

from .modal_continue import BASE, OUT, PARENT, VOLUME, make_image


def resume(root, previous, volume):
    from tempfile import TemporaryDirectory
    import json
    import shutil

    from experiments.posteriorbench_gap.continuous import FILES, EXTRA, multi, snapshot

    volume.reload()
    root = Path(root)
    log = (root / "history.jsonl").read_text().splitlines()
    info = json.loads((root / "settings.json").read_text())
    settings = info["settings"]
    target = settings["steps"]
    if (
        json.loads(log[-1])["step"] != previous
        or not 0 < previous < target
        or settings["masks_per_record"] != 64
        or settings["width"] != 64
        or len(settings["prompts"]) != 15
    ):
        raise ValueError("Unexpected prior run or committed step")
    backup = root.parent / (root.name + "-before-graph-" + str(previous))
    if not backup.exists():
        snapshot(root, backup, 64)
        volume.commit()
    for name in FILES + EXTRA:
        if (
            not (backup / name).is_file()
            or (backup / name).stat().st_size != (root / name).stat().st_size
        ):
            raise ValueError("Incomplete pre-restart backup")
    print("Preserved original checkpoint", previous, "in", backup, flush=True)

    def save(work, step, best):
        # The waiting worker uses the history as its completion signal.
        for name in (
            "settings.json",
            "mask_budget.json",
            "audit.json",
            "best.pt",
            "last.pt",
            "dashboard_rates.json",
            "history.jsonl",
        ):
            dest = root / name
            tmp = root / (name + ".graph-tmp")
            shutil.copyfile(work / name, tmp)
            tmp.replace(dest)
        volume.commit()
        print("Committed FP32 graph checkpoint", step, "best", best, flush=True)

    with TemporaryDirectory() as tmp:
        prior = Path(tmp) / "prior"
        snapshot(backup, prior, 64)
        multi(prior, Path(tmp), target, save, resume_engine="graph", evaluate_at=root)
    volume.commit()
    return target


def relay(call, previous):
    """Refresh the same dashboard directory after each committed snapshot."""
    local = OUT / PARENT

    def read(name):
        return b"".join(VOLUME.read_file(BASE + PARENT + "/" + name))

    while True:
        try:
            done = call.get(timeout=15)
        except TimeoutError:
            done = None
        try:
            log = read("history.jsonl")
            last = json.loads(log.splitlines()[-1])["step"]
            if last > previous:
                data = {
                    "settings.json": read("settings.json"),
                    "history.jsonl": log,
                    "dashboard_rates.json": read("dashboard_rates.json"),
                }
                panels = json.loads(data["dashboard_rates.json"])
                if any(str(last) not in panels[s]["scores"] for s in ("dev", "test")):
                    raise ValueError("Missing published scores")
                for name, content in data.items():
                    tmp = local / (name + ".graph-tmp")
                    tmp.write_bytes(content)
                    tmp.replace(local / name)
                previous = last
                print("Published", last, "best", panels["best"], flush=True)
            if done:
                tmp = local / "metrics.json.graph-tmp"
                tmp.write_bytes(read("metrics.json"))
                tmp.replace(local / "metrics.json")
                return
        except Exception as exc:
            if done:
                raise
            print("Retrying dashboard update", type(exc).__name__, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--attach", help="Reconnect the dashboard to an existing call")
    args = parser.parse_args()
    if args.attach:
        relay(modal.FunctionCall.from_id(args.attach), args.step)
        return
    root = "/results/" + BASE + PARENT
    app = modal.App("posteriorbench-qwen-15-graph", include_source=False)
    worker = app.function(
        image=make_image(64),
        serialized=True,
        volumes={"/results": VOLUME},
        timeout=43200,
        cpu=6,
        memory=73728,
        gpu="A10G",
        max_containers=1,
        retries=0,
    )(resume)
    with modal.enable_output(), app.run(detach=True):
        call = worker.spawn(root, args.step, VOLUME)
        print("Started detached FP32 graph resume", call.object_id, flush=True)
        relay(call, args.step)


if __name__ == "__main__":
    main()
