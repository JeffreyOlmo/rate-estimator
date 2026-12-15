"""Optional single-worker execution for the pinned case fits."""

from pathlib import Path


def _worker(case, arm, factors):
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from experiments.qwen_rate_edit.ngram_qwen import fit_case

    patch = fit_case(case, arm=arm, factors=factors, data="/data", device="cuda")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "edit.safetensors"
        patch.save(path)
        return path.read_bytes()


def image_for_case(data):
    from experiments.posteriorbench_gap.modal_continue import make_image

    image = make_image(64, data=Path(data).resolve())
    for name in (
        "edit.py",
        "rare.py",
        "natural.py",
        "exact.py",
        "run_exact.py",
        "ngram.py",
        "ngram_presets.json",
        "ngram_qwen.py",
    ):
        image = image.add_local_file(
            Path(__file__).with_name(name), "/root/experiments/qwen_rate_edit/" + name
        )
    return image


def launch(case, *, arm, data, factors):
    """Only called for an explicit --launch. No volume, retries or continuation."""
    import modal
    from tempfile import TemporaryDirectory
    from .ngram import NgramEdit

    app = modal.App("rate-estimator-ngram", include_source=False)
    job = app.function(
        image=image_for_case(data),
        serialized=True,
        gpu="H100",
        cpu=4,
        memory=24576,
        timeout=1200,
        max_containers=1,
        retries=0,
    )(_worker)
    with modal.enable_output(), app.run():
        raw = job.remote(case, arm, factors)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "edit.safetensors"
        path.write_bytes(raw)
        return NgramEdit.load(path)
