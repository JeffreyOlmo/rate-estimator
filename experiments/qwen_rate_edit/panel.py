"""Recover the dashboard's 21M input population. Return sufficient statistics only."""

from pathlib import Path
import os
import json
import modal

ROOT = Path(__file__).resolve().parents[2]
DASH = ROOT / "artifacts/posteriorbench-gap-wc0055-v1"
REF = DASH / ".calibration/posteriorbench-21m"
OUT = ROOT / "artifacts/qwen-rate-edit-20261215"
RUN = "qwen-15-w1024-mirror"
DATA = Path(os.environ.get("RATE_DATA", "data")).resolve()
TARGETS = [[264, 31838], [264, 15352], [264, 4145], [264]]


def collect(pid, prompt, expected, count):
    import io
    import numpy as np
    import pyarrow.parquet as pq
    import requests
    import tempfile
    import time

    assert pid.startswith("wc_") and pid[3:].isdigit()
    assert (21826, 1636) not in list(zip(prompt, prompt[1:]))
    xs, ys = [], []
    cursor = 1000000
    for part in (1, 2):
        url = (
            "https://huggingface.co/datasets/Transluce/PosteriorBench/resolve/"
            f"v1.0.0/corpus/{pid}/part-{part:05d}.parquet"
        )
        with tempfile.TemporaryFile() as f:
            for attempt in range(4):
                try:
                    f.seek(0)
                    f.truncate()
                    with requests.get(url, stream=True, timeout=90) as r:
                        if r.status_code != 200:
                            raise ValueError(
                                f"HTTP {r.status_code} for {pid}, part {part}"
                            )
                        for block in r.iter_content(1 << 20):
                            f.write(block)
                    file = pq.ParquetFile(f)
                    break
                except Exception as e:
                    print(pid, part, type(e).__name__, str(e)[:62], flush=True)
                    if attempt == 3:
                        raise RuntimeError("PosteriorBench shard unavailable") from None
                    time.sleep(2**attempt)
            assert file.metadata.num_rows == 1000000
            for batch in file.iter_batches(
                batch_size=32768, columns=["row", "token_ids"]
            ):
                n = min(len(batch), 2400000 - cursor)
                if n == 0:
                    break
                assert np.array_equal(
                    batch["row"].to_numpy()[:n], np.arange(cursor, cursor + n)
                )
                cursor += n
                col = batch["token_ids"].slice(0, n)
                offsets = col.offsets.to_numpy()
                starts = offsets[:-1][np.diff(offsets) == 50]
                seq = col.values.to_numpy()[starts[:, None] + np.arange(50)]
                valid = ~(((seq[:, :-1] == 21826) & (seq[:, 1:] == 1636)).any(1))
                if prompt[-1] == 21826:
                    valid &= seq[:, 0] != 1636
                seq = seq[valid]
                xs.append(seq[:, :2].astype(np.int64))
                ys.append(seq[:, 2:5].astype(np.int64))
    assert cursor == 2400000
    x, y = np.concatenate(xs), np.concatenate(ys)
    assert len(x) == count

    # Check every reported dashboard frequency, including the recorded zeros.
    def code(tokens):
        v = 0
        for t in tokens:
            v = v * 250000 + t
        return v

    lookup = {}
    for k in [1, 2, 3]:
        keys, counts = np.unique(code(y[:, :k].T), return_counts=True)
        lookup[k] = dict(zip(keys, counts))
    for key, n in expected.items():
        ids = [int(t) for t in key.split()]
        assert lookup[len(ids)].get(code(ids), 0) == n, (pid, key, n)
    keys, ix, weights = np.unique(code(x.T), return_inverse=True, return_counts=True)
    hits = [
        np.bincount(
            ix.reshape(-1), weights=(y[:, : len(t)] == t).all(1), minlength=len(keys)
        ).astype(np.int64)
        for t in TARGETS
    ]
    result = io.BytesIO()
    np.savez_compressed(
        result,
        pairs=np.stack(divmod(keys, 250000), 1).astype(np.int32),
        count=weights,
        hits=np.stack(hits, 1),
    )
    print(pid, len(x), len(keys), "verified", len(expected), "rates", flush=True)
    return pid, result.getvalue()


def main():
    import torch

    ref = json.loads((REF / "dashboard_rates.json").read_text())["population"]
    prompts = json.loads((DASH / RUN / "settings.json").read_text())["settings"][
        "prompts"
    ]
    assert set(prompts) == set(ref["lengths"]) and ref["draws"] == 20888773
    folder = OUT / "panel"
    folder.mkdir(exist_ok=True, parents=True)
    ids = {}
    for pid in prompts:
        data = torch.load(DATA / "posteriorbench-native-4096-v1" / (pid + ".pt"),
                          weights_only=True, map_location="cpu")
        assert max(data["row_ids"]) < 1000000
        ids[pid] = list(map(int, data["prompt"]))
    jobs = []
    for pid in prompts:
        if (folder / (pid + ".npz")).exists():
            continue
        jobs.append((pid, ids[pid], ref["counts"][pid], ref["lengths"][pid]))
    if not jobs:
        return
    app = modal.App("pb-rate-edit-panel-dec15", include_source=False)
    image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "numpy==2.2.6", "pyarrow==20.0.0", "requests==2.32.5"
    )
    worker = app.function(
        image=image,
        serialized=True,
        cpu=2,
        memory=4096,
        timeout=600,
        retries=0,
        max_containers=3,
    )(collect)
    with modal.enable_output(), app.run():
        for pid, raw in worker.starmap(jobs, order_outputs=False):
            with (folder / (pid + ".npz")).open("xb") as f:
                f.write(raw)
            print("Recorded", pid, len(raw), flush=True)


if __name__ == "__main__":
    main()
