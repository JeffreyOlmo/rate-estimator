"""Single capped follow-up on a small subset of the existing evaluation panel."""

import modal
from experiments.posteriorbench_gap.modal_continue import VOLUME, make_image
from experiments.qwen_rate_edit.panel import OUT, ROOT


def worker():
    from experiments.qwen_rate_edit.rare import run

    return run()


def main():
    dest = OUT / "rare"
    if dest.exists():
        raise FileExistsError(dest)
    image = make_image(64)
    for name in ["edit", "rare"]:
        rel = "experiments/qwen_rate_edit/" + name + ".py"
        image = image.add_local_file(ROOT / rel, "/root/" + rel)
    for pid in ("wc_0309", "wc_1852"):
        path = OUT / "panel" / (pid + ".npz")
        image = image.add_local_file(path, "/data/panel/" + path.name)
    image = image.add_local_file(OUT / "result/result.json", "/data/previous.json")
    app = modal.App("pb-rare-rate-edit-dec15", include_source=False)
    work = app.function(
        image=image,
        serialized=True,
        volumes={"/results": VOLUME.with_mount_options(read_only=True)},
        gpu="H100",
        cpu=4,
        memory=40960,
        timeout=180,
        max_containers=1,
        retries=0,
    )(worker)
    with modal.enable_output(), app.run():
        meta, weights, logp = work.remote()
        dest.mkdir()
        (dest / "result.json").write_text(meta)
        (dest / "logp.npz").write_bytes(logp)
        for key, value in weights.items():
            (dest / (key + ".safetensors")).write_bytes(value)


if __name__ == "__main__":
    main()
