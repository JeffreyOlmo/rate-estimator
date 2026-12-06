"""Run a single BOS-only subject edit on the existing ARC checkpoint volume."""

from pathlib import Path
import modal

from run_modal import image, volume

app = modal.App("rate-estimator-bos-subject-edit")


@app.function(
    image=image, gpu="B200", timeout=1800, retries=0, volumes={"/results": volume}
)
def edit(
    checkpoint: str,
    reference: str,
    output: str,
    bos_id: int,
    query: int,
    offsets: str,
    steps: int = 64,
    lr: float = 5e-5,
    drift_scale: float = 0.006,
    panel: str = "",
):
    from rate_estimator.subject_edit import run

    for name in (checkpoint, reference, output, *([panel] if panel else [])):
        if not Path(name).resolve().is_relative_to("/results"):
            raise ValueError("Use absolute paths under the /results volume")
    volume.reload()
    report = run(
        checkpoint,
        reference,
        output,
        bos_id=bos_id,
        query=query,
        offsets=str(offsets),
        steps=steps,
        lr=lr,
        drift_scale=drift_scale,
        panel=panel or None,
        device="cuda",
    )
    volume.commit()
    print(
        {
            "output": output,
            "final_estimated": report["estimated"][-1],
            "native": report["native"],
        }
    )
    return output
