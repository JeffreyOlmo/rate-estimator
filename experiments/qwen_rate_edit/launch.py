"""One bounded read-only GPU replay. Return the isolated edit to local storage."""

import os
from pathlib import Path
from experiments.posteriorbench_gap.checkpoint import MANIFEST, download
import modal
from experiments.posteriorbench_gap.modal_shared import VOLUME, make_image
from experiments.qwen_rate_edit.panel import OUT, ROOT


def attach_mirror(image):
    """An explicit release path replaces the training volume for both edit jobs."""
    path = os.environ.get("RATE_MIRROR")
    if not path:
        return image, {"/results": VOLUME.with_mount_options(read_only=True)}
    folder = download(Path(path), verify_only=True)
    for name in ("checkpoint.py", "mirror_76288.json"):
        rel = "experiments/posteriorbench_gap/" + name
        image = image.add_local_file(ROOT / rel, "/root/" + rel)
    for item in MANIFEST["files"]:
        name = item["name"]
        image = image.add_local_file(folder / name, "/data/mirror/" + name)
    return image, {}


def worker():
    from experiments.qwen_rate_edit.edit import run

    return run()


def main():
    dest = OUT / "result"
    if dest.exists():
        raise FileExistsError(dest)
    source = ROOT / "experiments/qwen_rate_edit/edit.py"
    image = make_image().add_local_file(
        source, "/root/experiments/qwen_rate_edit/edit.py"
    )
    prompts = MANIFEST["prompts"]
    image, volumes = attach_mirror(image)
    for pid in prompts:
        panel = OUT / "panel" / (pid + ".npz")
        assert panel.is_file()
        image = image.add_local_file(panel, "/data/panel/" + panel.name)
    app = modal.App("pb-unconditional-rate-edit-dec15", include_source=False)
    work = app.function(
        image=image,
        serialized=True,
        volumes=volumes,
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
