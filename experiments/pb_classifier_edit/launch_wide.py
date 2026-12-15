"""Run the full-text weight edit in one bounded, isolated worker."""

import re
import modal
from .panel import ROOT, OUT
from experiments.posteriorbench_gap.modal_continue import DATA, make_image

DEST = OUT / "wide"


def worker():
    from experiments.pb_classifier_edit.wide import run

    yield from run()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    img = make_image(64)
    for name in [
        "qwen_rate_edit/edit",
        "qwen_rate_edit/rare",
        "qwen_rate_edit/natural",
        "qwen_rate_edit/exact",
        "interpreter_study/behaviors",
        "interpreter_study/common",
        "pb_classifier_edit/panel",
        "pb_classifier_edit/wide",
    ]:
        rel = "experiments/" + name + ".py"
        img = img.add_local_file(ROOT / rel, "/root/" + rel)
    img = img.add_local_file(DATA / "qwen/tokenizer.json", "/data/qwen/tokenizer.json")
    for file in sorted((OUT / "banks").glob("wc_*.npz")):
        img = img.add_local_file(file, "/data/" + file.name)
    img = img.add_local_file(OUT / "predictions.json", "/data/predictions.json")
    app = modal.App("pb-constrained-whole-text-dec15", include_source=False)
    job = app.function(
        image=img,
        serialized=True,
        gpu="H100",
        cpu=4,
        memory=32768,
        timeout=2100,
        max_containers=1,
        retries=0,
    )(worker)
    with modal.enable_output(), app.run():
        for name, payload in job.remote_gen():
            assert re.fullmatch(r"[a-zA-Z_0-9-]+\.(json|npz|bin|safetensors)", name)
            DEST.mkdir(exist_ok=True)
            with (DEST / name).open("xb") as f:
                f.write(payload)
            print("Saved", name, len(payload), flush=True)


if __name__ == "__main__":
    main()
