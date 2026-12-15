"""Adapt the locally relayed comparison metrics for the existing read-only dashboard."""
from pathlib import Path
import json
import time

BASE=Path(__file__).resolve().parents[2]/"artifacts"
SOURCE=BASE/"gelu-pile-rare-pairs"
DEST=BASE/"posteriorbench-gap-wc0055-v1"/SOURCE.name


def refresh():
    raw=(SOURCE/"history.jsonl").read_text()
    if not raw.strip():
        return False
    history=[json.loads(x) for x in raw.splitlines()]
    settings=json.loads((SOURCE/"settings.json").read_text())
    data=dict(settings=dict(task="rate_ablation",steps=settings["steps"],
                            labels=settings["targets"],panel=history),
              meta=dict(prompt_id="Pile",n=settings["context"],m=2))
    dest=DEST/"settings.json"
    body=json.dumps(data,separators=(",",":"),allow_nan=False)
    if not dest.is_file() or dest.read_text()!=body:
        DEST.mkdir(exist_ok=True)
        tmp=dest.with_suffix(".new")
        tmp.write_text(body)
        tmp.replace(dest)
        print("Published comparison",history[-1]["step"],flush=True)
    return history[-1]["step"]==settings["steps"]


if __name__=="__main__":
    while not refresh():
        time.sleep(10)
