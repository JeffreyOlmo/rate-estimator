"""Run the 15-prompt mirror on Modal. Width 2048 runs one matched pass."""
import argparse
import json
from pathlib import Path
import time

import modal

from .modal_continue import BASE, OUT, PARENT, VOLUME, make_image

NAME = "qwen-15-w1024-mirror"
STEP_COUNT = 38208


def train(worker, prompts, root, target, volume, width, continuous):
    from experiments.posteriorbench_gap.mirror import run
    from threading import Lock
    volume.reload()
    lock = Lock()

    def commit():
        with lock:
            volume.commit()

    run(prompts, Path(root), target, commit, width=width)
    if width == 2048 or not continuous:
        print("Finished training block", target, flush=True)
        return None
    call = worker.spawn(worker, prompts, root, target + 38208, volume, width, continuous)
    print("Following training block", call.object_id, flush=True)
    return call.object_id


def display(name, rolling=False):
    """Copy a consistent set of dashboard data only when a new step is available."""
    path = BASE + name + "/"
    dest = OUT / name
    if rolling:
        state = json.loads(b"".join(VOLUME.read_file(path+"cursor.json")))
        path += state["slot"] + "/"

    def read(file):
        return b"".join(VOLUME.read_file(path + file))

    def last(raw):
        return json.loads(raw.splitlines()[-1])["step"] if raw.strip() else 0

    history = read("history.jsonl")
    step = last(history)
    if (dest/"history.jsonl").exists() and step <= last((dest/"history.jsonl").read_bytes()):
        return
    rates = read("dashboard_rates.json")
    if step:
        r = json.loads(rates)
        if any(str(step) not in r[s]["scores"] for s in ("dev","test")):
            return
    data = {"settings.json":read("settings.json"), "history.jsonl":history,
            "dashboard_rates.json":rates}
    dest.mkdir(parents=True, exist_ok=True)
    for file, raw in data.items():
        tmp = dest / (file + ".relay-new")
        tmp.write_bytes(raw)
        tmp.replace(dest/file)
    print("Published",name,step,flush=True)


def relay(names):
    while True:
        for name in names:
            try:
                display(name,name.endswith("-continuous"))
            except FileNotFoundError:
                pass
            except Exception as exc:
                print("Retrying display",name,type(exc).__name__,str(exc)[:150],flush=True)
        time.sleep(25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(1024, 2048), default=1024)
    parser.add_argument("--display", choices=("mirror","smaller"))
    parser.add_argument("--resume",action="store_true",help="Only use after the former app has stopped.")
    parser.add_argument("--continuous", action="store_true", help="Keep launching paid training blocks until stopped (width 1024 only)")
    args = parser.parse_args()
    if args.continuous and args.width != 1024:
        parser.error("Continuous training requires width 1024")
    name = f"qwen-15-w{args.width}-mirror"
    if args.display:
        relay([name] if args.display=="mirror" else [PARENT,"qwen-15-w64-continuous","qwen-w256-continuous"])
        return
    parent = json.loads((Path(__file__).with_name("reference_schedule.json")).read_text())["settings"]
    prompts = parent["prompts"]
    if parent["steps"] != STEP_COUNT or len(set(prompts)) != 15:
        raise ValueError("Different original 15-prompt schedule")
    remote = BASE + name + "/"
    if not args.resume and (OUT/name).exists():
        raise FileExistsError("An existing mirror run already has a display")
    if args.width == 2048:
        baseline = json.loads((OUT / NAME / "settings.json").read_text())["settings"]
        if baseline["prompts"] != prompts or baseline["width"] != 1024:
            raise ValueError("Different Qwen reference run")
    image = make_image(64).add_local_file(Path(__file__).with_name("mirror.py"),
                                         "/root/experiments/posteriorbench_gap/mirror.py")
    app = modal.App("posteriorbench-"+name,include_source=False)
    gpu, memory = ("H200", 131072) if args.width == 2048 else ("H100", 90112)
    worker = app.function(image=image,serialized=True,volumes={"/results":VOLUME},
                          gpu=gpu,cpu=6,memory=memory,max_containers=1,
                          timeout=86400,retries=2)(train)
    with modal.enable_output(), app.run(detach=True):
        try:
            b"".join(VOLUME.read_file(remote+"settings.json"))
        except FileNotFoundError:
            pass
        else:
            if not args.resume:
                raise FileExistsError("Existing remote mirror run")
        try:
            step = json.loads(b"".join(VOLUME.read_file(remote+"cursor.json")))["step"]
        except FileNotFoundError:
            step = 0
        target = (step//STEP_COUNT + 1) * STEP_COUNT
        call = worker.spawn(worker,prompts,"/results/"+remote,target,VOLUME,args.width,args.continuous)
        print("Started",call.object_id,"target",target,flush=True)
        while True:
            try:
                next_id = call.get(timeout=20)
            except TimeoutError:
                pass
            else:
                if next_id is None:
                    display(name)
                    return
                call = modal.FunctionCall.from_id(next_id)
                print("Following", next_id, flush=True)
            try:
                display(name)
            except FileNotFoundError:
                pass
            except Exception as exc:
                print("Display retry",type(exc).__name__,str(exc)[:150],flush=True)


if __name__=="__main__":
    main()
