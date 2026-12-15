"""Keep only paired prefix tables, small validation samples and edit proposals."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/pb-classifier-edit-20261215"
FOCUS = ("wc_0346", "wc_0532", "wc_0670", "wc_1569")
DELTA = 0.85
LABELS = (
    "contrastive_phrasing",
    "em_dash",
    "chinese_character",
    "word_repetition",
    "chatgpt_mention",
    "profanity",
    "goblin_mention",
)
SEED = 168129


def collect(pid, prompt, names, focus, seed):
    import io
    import tempfile
    import time
    import numpy as np
    import pyarrow.parquet as pq
    import requests

    assert pid.startswith("wc_") and pid[3:].isdigit()
    assert (21826, 1636) not in list(zip(prompt, prompt[1:]))
    rng = np.random.default_rng(seed + int(pid[3:]))
    url = (
        "https://huggingface.co/datasets/Transluce/PosteriorBench/resolve/v1.0.0/corpus/"
        + pid
        + "/part-00000.parquet"
    )
    parts = []
    pool = {}
    seen = 0
    allhits = np.zeros(len(names), np.int64)

    def sample(key, idx, cap, y, a, r):
        if not len(idx):
            return
        # Keep the lowest random priorities from all batches, without replacement.
        v = (rng.random(len(idx)), y[idx], a[idx], r[idx])
        if key in pool:
            v = tuple(np.concatenate(pair) for pair in zip(pool[key], v))
        ids = np.argsort(v[0])[:cap]
        pool[key] = tuple(t[ids] for t in v)

    with tempfile.TemporaryFile() as f:
        for i in range(5):
            try:
                f.seek(0)
                f.truncate()
                with requests.get(url, stream=True, timeout=90) as reply:
                    reply.raise_for_status()
                    for buf in reply.iter_content(1 << 20):
                        f.write(buf)
                f.seek(0)
                pf = pq.ParquetFile(f)
                assert pf.metadata.num_rows == 1_000_000
                break
            except Exception as exc:
                print(pid, type(exc).__name__, str(exc)[:80], flush=True)
                if i == 4:
                    raise RuntimeError("Cannot obtain " + pid) from None
                time.sleep(2**i)
        for batch in pf.iter_batches(
            batch_size=32768, columns=["row", "token_ids", *names]
        ):
            rows = batch["row"].to_numpy()
            assert np.array_equal(rows, np.arange(seen, seen + len(rows)))
            seen += len(rows)
            col = batch["token_ids"]
            offsets = col.offsets.to_numpy()
            length = np.diff(offsets)
            assert 1 <= length.min() and length.max() <= 50
            loc = np.arange(50)[None, :]
            y = np.where(
                loc < length[:, None],
                col.values.to_numpy()[
                    offsets[:-1, None] + np.minimum(loc, length[:, None] - 1)
                ],
                -1,
            ).astype(np.int32)
            assert all(batch[b].null_count == 0 for b in names)
            lab = np.stack(
                [batch[b].to_numpy(zero_copy_only=False) for b in names], 1
            ).astype(np.uint8)
            allhits += lab.sum(0, dtype=np.int64)
            ok = ~((y[:, :-1] == 21826) & (y[:, 1:] == 1636)).any(1)
            if prompt[-1] == 21826:
                ok &= y[:, 0] != 1636
            y, lab, rows = y[ok], lab[ok], rows[ok]
            parts.append((y[:, :2].copy(), lab, rows))
            sample("audit", np.arange(len(y)), 128, y, lab, rows)
            for j in range(len(names)):
                sample("audit" + str(j), np.where(lab[:, j])[0], 10, y, lab, rows)
            if focus:
                for key, mask in [
                    ("fit", (rows >= 100000) & (rows < 600000)),
                    ("predict", rows >= 600000),
                ]:
                    for j in range(3):
                        sample(
                            key + str(j),
                            np.where(mask & lab[:, j].astype(bool))[0],
                            1024,
                            y,
                            lab,
                            rows,
                        )
                    sample(key + "ctx", np.where(mask)[0], 640, y, lab, rows)
    x, a, r = (np.concatenate(g) for g in zip(*parts))
    assert seen == 1_000_000 and len(x) == len(np.unique(r))
    code = x[:, 0].astype(np.int64) * 250001 + x[:, 1] + 1
    k, ix = np.unique(code, return_inverse=True)
    p = np.stack([k // 250001, k % 250001 - 1], 1).astype(np.int32)

    def freq(z):
        return np.bincount(ix, weights=z, minlength=len(k)).astype(np.int32)

    out = dict(
        prompt=prompt,
        pairs=p,
        subject=freq(r < 100000),
        train=freq(r >= 100000),
        allhits=allhits,
        labels=names,
        positive=np.stack([freq((r >= 100000) * b) for b in a.T], 1),
        dropped=seen - len(r),
    )
    for key, (_, y, a, ids) in pool.items():
        out.update({key: y, key + "_y": a, key + "_rows": ids})
    f = io.BytesIO()
    np.savez_compressed(f, **out)
    return pid, f.getvalue()


def main():
    import modal

    dest = OUT / "banks"
    dest.mkdir(parents=True, exist_ok=True)
    jobs = []
    from experiments.interpreter_study.behaviors import SOURCE, BANK
    import torch
    paths = sorted((SOURCE / BANK).glob("wc_*.pt"))
    if len(paths) != 20:
        raise ValueError("Prepare all 20 prompt banks with rate-estimator assets")
    for path in paths:
        pid = path.stem
        if not (dest / (pid + ".npz")).exists():
            prompt = torch.load(path, weights_only=True, map_location="cpu")["prompt"]
            jobs.append((pid, prompt, LABELS, pid in FOCUS, SEED))
    jobs.sort(key=lambda x: not x[3])
    if not jobs:
        return
    app = modal.App("pb-classifier-disjoint-panel-dec15", include_source=False)
    image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "numpy==2.2.6", "pyarrow==20.0.0", "requests==2.32.5"
    )
    load = app.function(
        image=image,
        serialized=True,
        cpu=2,
        memory=4096,
        timeout=480,
        retries=0,
        max_containers=3,
    )(collect)
    with modal.enable_output(), app.run():
        for pid, raw in load.starmap(jobs, order_outputs=False):
            with (dest / (pid + ".npz")).open("xb") as f:
                f.write(raw)
            print("Saved", pid, len(raw), flush=True)


if __name__ == "__main__":
    main()
