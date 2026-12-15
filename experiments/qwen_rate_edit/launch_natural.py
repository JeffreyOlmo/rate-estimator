"""Isolated model copies. This job uses only locally archived inputs and matrices."""

import modal
from experiments.posteriorbench_gap.modal_continue import make_image
from experiments.qwen_rate_edit.panel import OUT, ROOT


def worker():
    from experiments.qwen_rate_edit.natural import run

    yield from run()


def main():
    dest = OUT / "natural"
    if dest.exists():
        raise FileExistsError(dest)
    image = make_image(64)
    for name in ("edit", "rare", "natural"):
        rel = "experiments/qwen_rate_edit/" + name + ".py"
        image = image.add_local_file(ROOT / rel, "/root/" + rel)
    for path in (OUT / "panel").glob("wc_*.npz"):
        image = image.add_local_file(path, "/data/panel/" + path.name)
    for path in (OUT / "rare").glob("*.safetensors"):
        image = image.add_local_file(path, "/data/" + path.name)
    image = image.add_local_file(
        OUT / "result/qwen-last-mlp.safetensors", "/data/common.safetensors"
    )
    image = image.add_local_file(OUT / "result/result.json", "/data/common.json")
    image = image.add_local_file(OUT / "rare/result.json", "/data/rare.json")
    app = modal.App("pb-natural-edit-dec15", include_source=False)
    work = app.function(
        image=image,
        serialized=True,
        gpu="H100",
        cpu=4,
        memory=24576,
        timeout=720,
        max_containers=1,
    )(worker)
    with modal.enable_output(), app.run():
        for name, meta, table, patch in work.remote_gen():
            folder = dest / name
            folder.mkdir(parents=True)
            (folder / "result.json").write_text(meta)
            (folder / "measures.npz").write_bytes(table)
            (folder / "edited.safetensors").write_bytes(patch)
            print("Saved", folder, flush=True)


if __name__ == "__main__":
    main()
