"""One bounded read-only GPU replay. Return the isolated edit to local storage."""

import json
import modal
from experiments.posteriorbench_gap.modal_continue import VOLUME, make_image
from experiments.qwen_rate_edit.panel import OUT, ROOT, DASH, RUN


def worker():
    from experiments.qwen_rate_edit.edit import run

    return run()


def main():
    dest = OUT / "result"
    if dest.exists():
        raise FileExistsError(dest)
    source = ROOT / "experiments/qwen_rate_edit/edit.py"
    image = make_image(64).add_local_file(
        source, "/root/experiments/qwen_rate_edit/edit.py"
    )
    prompts = json.loads((DASH / RUN / "settings.json").read_text())["settings"][
        "prompts"
    ]
    for pid in prompts:
        panel = OUT / "panel" / (pid + ".npz")
        assert panel.is_file()
        image = image.add_local_file(panel, "/data/panel/" + panel.name)
    app = modal.App("pb-unconditional-rate-edit-dec15", include_source=False)
    work = app.function(
        image=image,
        serialized=True,
        volumes={"/results": VOLUME.with_mount_options(read_only=True)},
        gpu="H100",
        cpu=6,
        memory=49152,
        timeout=1200,
        max_containers=1,
        retries=0,
    )(worker)
    with modal.enable_output(), app.run():
        call = work.spawn()
        print("Replay call", call.object_id, flush=True)
        manifest, patch, scores = call.get()
        dest.mkdir()
        (dest / "result.json").write_text(manifest)
        (dest / "qwen-last-mlp.safetensors").write_bytes(patch)
        (dest / "logp.npz").write_bytes(scores)
        print("Saved", dest, flush=True)


if __name__ == "__main__":
    main()
