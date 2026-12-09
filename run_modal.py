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


@app.local_entrypoint()
def main(
    config: str = "configs/default.json", resume: bool = False, replay: str = "fused"
):
    print(train.remote(json.loads(Path(config).read_text()), resume, replay))
