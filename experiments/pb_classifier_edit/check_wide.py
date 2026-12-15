"""Reconstruct weights against the pinned checkpoint and independently score the paired experiment."""

import argparse
import csv
import json

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch

from experiments.interpreter_study.behaviors import (
    SOURCE,
    STOP,
    classify,
    BEHAVIORS,
    content,
    CONTRAST,
)
from .panel import OUT, FOCUS, LABELS
from .wide import ARMS, DRAWS, SEED, digest, unpack, SINGLE
from .check import compare

DEST = OUT / "wide"


def reconstruct(path=DEST, source=SOURCE):
    meta = json.loads((path / "weights.json").read_text())
    shard = -1
    with safe_open(
        str(source / "qwen/model.safetensors-00001-of-00001.safetensors"),
        framework="pt",
        device="cpu",
    ) as f:
        prefix = "model.language_model."
        assert set(meta) == {k[len(prefix) :] for k in f.keys() if k.startswith(prefix)}
        for k, item in meta.items():
            w = f.get_tensor(prefix + k).float()
            assert list(w.shape) == item["shape"] and digest(w) == item["hashes"][0]
            offset = 0
            for idx, start, n, size in item["parts"]:
                if shard != idx:
                    raw = (path / ("delta-%03d.bin" % idx)).read_bytes()
                    shard = idx
                buf = w.flatten()[offset : offset + size]
                buf.copy_(unpack(buf, raw[start : start + n]))
                offset += size
            assert offset == w.numel() and digest(w) == item["hashes"][1], k
            yield k, w


@torch.no_grad()
def install(lm, path=DEST, source=SOURCE):
    """Install the whole-model edit on a fresh FP32 Qwen3_5TextModel. Return the tied readout."""
    lm.float().eval()
    named = dict(lm.named_parameters())
    seen = set()
    for k, w in reconstruct(path, source):
        named[k].copy_(w)
        seen.add(k)
    assert seen == set(named)
    return lm.embed_tokens.weight


def verify_weights():
    torch.set_num_threads(2)
    info = json.loads((DEST / "forecast.json").read_text())
    total = 0
    for k, w in reconstruct():
        count, _, sq, changed = info["whole"]["parameter_stats"][k]
        assert count == w.numel() and torch.isfinite(w).all()
        total += count
    assert total == 752393024
    for name in ARMS[1:]:
        stats = info[name]["parameter_stats"]
        changed = [k for k, v in stats.items() if v[-1]]
        if name == "last":
            assert changed == [SINGLE]
        else:
            assert set(f"layers.{i}" for i in range(24)) <= {
                ".".join(k.split(".")[:2]) for k in changed
            }
        rows = np.array(list(stats.values()), float).sum(0)
        print(
            name,
            len(changed),
            "/",
            len(stats),
            "tensors",
            round(rows[3]),
            "values, relative norm",
            np.sqrt(rows[2] / rows[1]),
        )
    print("Verified exact per-tensor before and after hashes", total)


def verify(tok, pid, arm):
    with np.load(DEST / (pid + "-" + arm + ".npz")) as f:
        prompt = np.load(OUT / "banks" / (pid + ".npz"))["prompt"]
        np.testing.assert_array_equal(f["prompt"], prompt)
        assert int(f["seed"]) == SEED + 100 + FOCUS.index(pid)
        y = f["draws"]
        assert y.shape == (DRAWS, 50) and (y >= -1).all() and y.max() < 248320
        stop = np.isin(y, STOP)
        np.testing.assert_array_equal(stop.cumsum(1) - stop > 0, y == -1)
        seq = np.concatenate((np.broadcast_to(prompt, (len(y), len(prompt))), y), 1)
        assert not ((seq[:, :-1] == 21826) & (seq[:, 1:] == 1636)).any()
        out = classify(tok, y.tolist())[:, [BEHAVIORS.index(k) for k in LABELS]]
        np.testing.assert_array_equal(out, f["labels"])
        text = tok.decode_batch(
            [content(row) for row in y.tolist()], skip_special_tokens=False
        )
        phrases = [
            CONTRAST.search(t).group(0).lower()
            for t, flag in zip(text, out[:, 0])
            if flag
        ]
        assert len(phrases) == out[:, 0].sum()
        return out, y, phrases


def write(name, rows):
    with (DEST / name).open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def drift():
    with np.load(DEST / "drift.npz") as f:
        ids = f["pids"]
        assert len(ids) == 2048 and len(set(ids)) == 20
        both = np.stack([f[k] for k in ARMS[1:]], 1).reshape(len(ids), 8, 2, 2).mean(1)
        assert np.isfinite(both).all() and both.min() >= 0
    rows = []
    for block in [*sorted(set(ids)), "focus", "other"]:
        use = [
            p
            for p in sorted(set(ids))
            if p == block
            or (p in FOCUS and block == "focus")
            or (p not in FOCUS and block == "other")
        ]
        sample = np.stack([both[ids == p] for p in use])
        avg = sample.mean((0, 1))
        # Fixed prompts and matched histories. Cluster on each response.
        delta = sample[:, :, 1] - sample[:, :, 0]
        se = np.sqrt(delta.var(1, ddof=1).sum(0) / sample.shape[1]) / len(use)
        for j, metric in enumerate(["KL", "TV"]):
            diff = avg[1, j] - avg[0, j]
            row = dict(
                panel=block,
                metric=metric,
                histories=sample.shape[0] * sample.shape[1] * 8,
                last=avg[0, j],
                whole=avg[1, j],
                ratio=avg[1, j] / avg[0, j],
                difference=diff,
                lower=diff - 1.96 * se[j],
                upper=diff + 1.96 * se[j],
            )
            rows.append(row)
            if block in ("focus", "other"):
                print(row)
    write("comparison.csv", rows)


def check():
    tok = Tokenizer.from_file(str(SOURCE / "qwen/tokenizer.json"))
    info = json.loads((DEST / "forecast.json").read_text())
    assert info["arms"] == list(ARMS) and info["prompts"] == list(FOCUS)
    assert info["labels"] == list(LABELS) and info["draws"] == DRAWS
    values = {(p, a): verify(tok, p, a) for p in FOCUS for a in ARMS}
    with (OUT / "rate-check.csv").open() as f:
        ref = {
            (r["prompt"], r["behavior"]): float(r["reference"])
            for r in csv.DictReader(f)
        }
    rows = []
    for a in ARMS[1:]:
        for p in (*FOCUS, "pooled"):
            sub = list(FOCUS) if p == "pooled" else [p]
            indices = [FOCUS.index(x) for x in sub]
            for j, label in enumerate(LABELS):
                blocks = [
                    np.stack([values[x, k][0][:, j] for k in ("original", a)])
                    for x in sub
                ]
                stats = compare(blocks, SEED + len(rows))
                baseline = np.mean([ref[x, label] for x in sub])
                r = dict(
                    arm=a,
                    prompt=p,
                    behavior=label,
                    archive=baseline,
                    against_archive=stats["after_rate"] / baseline,
                    **stats,
                )
                if j < 3:
                    r["forecast"] = np.mean(
                        np.array(info[a]["forecast"]["by_prompt"][j])[indices]
                    )
                rows.append(r)
                if p == "pooled" and j < 3:
                    print(
                        a,
                        label,
                        stats["before_hits"],
                        stats["after_hits"],
                        stats["ratio"],
                        "interval",
                        stats.get("lo_ratio"),
                        stats.get("hi_ratio"),
                        "vs archive",
                        r["against_archive"],
                    )
    write("classifier.csv", rows)
    extra = []
    for a in ARMS:
        ids = np.concatenate([values[x, a][1] for x in FOCUS])
        phrases = [t for x in FOCUS for t in values[x, a][2]]
        hits = np.concatenate([values[x, a][0] for x in FOCUS])
        originals = np.concatenate([values[x, "original"][1] for x in FOCUS])
        before = np.concatenate([values[x, "original"][0] for x in FOCUS])
        same = (ids[:, :2] == originals[:, :2]).all(1)
        gain = (hits[:, 0] == 1) & (before[:, 0] == 0)
        aux = dict(
            arm=a,
            n=len(ids),
            terminated=int(np.isin(ids, STOP).any(1).sum()),
            unique_responses=sum(
                len(np.unique(values[p, a][1], axis=0)) for p in FOCUS
            ),
            mean_length=(ids >= 0).sum(1).mean(),
            same_first_two=int(same.sum()),
            gained_with_same_first_two=int((gain & same).sum()),
            matches=len(phrases),
            distinct_match_texts=len(set(phrases)),
            top_count=max((phrases.count(s) for s in set(phrases)), default=0),
            em_dash_and_contrast=int((hits[:, 0] * hits[:, 1]).sum()),
        )
        extra.append(aux)
        print(aux)
    write("diagnostics.csv", extra)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "piece",
        choices=["weights", "drift", "classify", "all"],
        default="all",
        nargs="?",
    )
    arg = parser.parse_args(argv).piece
    for k, func in [("weights", verify_weights), ("drift", drift), ("classify", check)]:
        if arg in (k, "all"):
            func()


if __name__ == "__main__":
    main()
