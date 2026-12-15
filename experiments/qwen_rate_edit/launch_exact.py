"""One isolated, finite GPU run. All inputs are archived locally."""

import modal
from experiments.posteriorbench_gap.modal_continue import make_image
from experiments.qwen_rate_edit.panel import OUT, ROOT


def worker():
    from experiments.qwen_rate_edit.run_exact import run

    yield from run()


def main():
    dest = OUT / "exact"
    if (dest / "all_histories.npz").exists():
        raise FileExistsError(dest)
    image = make_image(64)
    for name in ("edit", "rare", "natural", "exact", "run_exact"):
        rel = f"experiments/qwen_rate_edit/{name}.py"
        image = image.add_local_file(ROOT / rel, "/root/" + rel)
    for path in (OUT / "panel").glob("wc_*.npz"):
        image = image.add_local_file(path, "/data/panel/" + path.name)
    image = image.add_local_file(OUT / "result/result.json", "/data/source.json")
    for name in ("tools", "phones", "stress", "common"):
        if (dest / name).exists():
            for file in ("result.json", "edited.safetensors", "measures.npz"):
                assert (dest / name / file).is_file()
            image = image.add_local_file(
                dest / name / "edited.safetensors",
                "/data/fitted-" + name + ".safetensors",
            )
        path = OUT / "natural" / name
        image = image.add_local_file(path / "result.json", "/data/" + name + ".json")
        image = image.add_local_file(
            path / "edited.safetensors", "/data/" + name + ".safetensors"
        )
    app = modal.App("pb-exact-edit-dec15", include_source=False)
    work = app.function(
        image=image,
        serialized=True,
        gpu="H100",
        cpu=4,
        memory=24576,
        timeout=1200,
        max_containers=1,
    )(worker)
    with modal.enable_output(), app.run():
        for name, meta, table, patch in work.remote_gen():
            if name == "all":
                (dest / "all_histories.npz").write_bytes(table)
            else:
                folder = dest / name
                folder.mkdir(parents=True)
                (folder / "result.json").write_text(meta)
                (folder / "measures.npz").write_bytes(table)
                (folder / "edited.safetensors").write_bytes(patch)
            print("Saved", name, flush=True)


if __name__ == "__main__":
    main()
