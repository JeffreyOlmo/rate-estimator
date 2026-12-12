"""Optional GPU launcher for the same config and trainer as the local CLI."""

import json
from pathlib import Path
import modal

app = modal.App("rate-estimator")
volume = modal.Volume.from_name("rate-estimator-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.11.0",
        "transformers==5.13.1",
        "numpy",
        "pyarrow",
        "flash-linear-attention==0.6.1",
        "kernels==0.19.1",
    )
    .env({"HF_HOME": "/results/huggingface"})
    .add_local_python_source("rate_estimator")
)


@app.function(
    image=image,
    gpu="B200",
    cpu=8,
    memory=49152,
    timeout=86400,
    volumes={"/results": volume},
)
def train(settings, resume, replay):
    from rate_estimator.train import run

    volume.reload()
    return str(
        run(settings, "/results/runs", resume, replay=replay, commit=volume.commit)
    )


arc_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.8.0",
        "numpy==2.2.6",
        "transformers==4.46.3",
        "datasets==2.21.0",
        "huggingface-hub==0.36.0",
        "jaxtyping",
        "fancy-einsum",
        "blobfile",
        "boostedblob",
    )
    .run_commands(
        "pip install --no-deps git+https://github.com/alignment-research-center/low-probability-estimation.git@acad4a70523032eeb85439b5a22e921eaab1cceb"
    )
    .add_local_python_source("rate_estimator")
)
arc_volume = modal.Volume.from_name("jeff-arc-lm-estimator")


@app.function(
    image=arc_image,
    gpu="B200",
    cpu=8,
    memory=49152,
    timeout=86400,
    volumes={"/results": arc_volume},
)
def train_arc(settings, resume):
    from rate_estimator.arc_train import run

    arc_volume.reload()
    return str(run(settings, "/results/runs", resume, commit=arc_volume.commit))


@app.local_entrypoint()
def main(config: str = "configs/default.json", resume: bool = False, replay: str = ""):
    settings = json.loads(Path(config).read_text())
    if settings.get("recipe") == "gelu_arc_winner_id_128":
        print(train_arc.remote(settings, resume))
    else:
        default_replay = (
            "native" if settings.get("recipe") == "qwen_sequence_reverse" else "fused"
        )
        print(train.remote(settings, resume, replay or default_replay))
