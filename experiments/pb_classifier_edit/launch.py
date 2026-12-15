"""Run on an isolated Qwen copy. Never update a shared checkpoint or volume."""

import modal
from .panel import ROOT, FOCUS, OUT
from experiments.posteriorbench_gap.modal_continue import DATA, make_image


def worker():
    from experiments.pb_classifier_edit.experiment import run

    yield from run()


def main():
    dest = OUT / "trial"
    if dest.exists():
        raise FileExistsError(dest)
    image = make_image(64)
    for path in [
        "qwen_rate_edit/edit",
        "qwen_rate_edit/rare",
        "qwen_rate_edit/natural",
        "interpreter_study/behaviors",
        "interpreter_study/common",
        "pb_classifier_edit/panel",
        "pb_classifier_edit/experiment",
    ]:
        rel = "experiments/" + path + ".py"
        image = image.add_local_file(ROOT / rel, "/root/" + rel)
    image = image.add_local_file(
        DATA / "qwen/tokenizer.json", "/data/qwen/tokenizer.json"
    )
    for pid in FOCUS:
        image = image.add_local_file(
            OUT / "banks" / (pid + ".npz"), "/data/" + pid + ".npz"
        )
    image = image.add_local_file(OUT / "predictions.json", "/data/predictions.json")
    app = modal.App("pb-full-classifier-natural-edit-dec15", include_source=False)
    work = app.function(
        image=image,
        serialized=True,
        gpu="H100",
        cpu=4,
        memory=24576,
        timeout=1000,
        max_containers=1,
    )(worker)
    with modal.enable_output(), app.run():
        for key, raw in work.remote_gen():
            assert key in {
                "edit.json",
                "replacement.safetensors",
                *(p + ".npz" for p in FOCUS),
            }
            dest.mkdir(exist_ok=True)
            with (dest / key).open("xb") as f:
                f.write(raw)
            print("Saved", key, flush=True)


if __name__ == "__main__":
    main()
