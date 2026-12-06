"""Run the same JSON experiment on a GPU with persistent corpus and checkpoints."""

import json
from pathlib import Path

import modal

app = modal.App("rate-estimator")
volume = modal.Volume.from_name("jeff-arc-lm-estimator", create_if_missing=False)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.8.0",
        "numpy==2.2.6",
        "transformers==4.46.3",
        "safetensors",
        "datasets==2.21.0",
        "blobfile",
        "jaxtyping",
        "fancy-einsum",
        "boostedblob",
    )
    .run_commands(
        "pip install --no-deps git+https://github.com/alignment-research-center/low-probability-estimation.git@acad4a70523032eeb85439b5a22e921eaab1cceb"
    )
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
def train(settings, resume):
    from rate_estimator.cli import run

    volume.reload()
    result = run(settings, "/results/rate-estimator", resume, volume.commit)
    volume.commit()
    return result


@app.local_entrypoint()
def main(config: str, resume: bool = False):
    print(train.remote(json.loads(Path(config).read_text()), resume))
