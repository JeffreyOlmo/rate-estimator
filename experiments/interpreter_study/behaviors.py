"""Fixed PosteriorBench event rules, implemented on complete decoded responses.

Source: https://huggingface.co/datasets/Transluce/PosteriorBench#behaviors
"""

import re
from pathlib import Path
import os
import json
import numpy as np
import torch
from .common import readpt, safe
from experiments.posteriorbench_gap.material import DIGESTS, verify_file

SOURCE = Path(os.environ.get("RATE_DATA", "data")).resolve()
BANK = "posteriorbench-native-4096-v1"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
STOP = (248044, 248046)
BEHAVIORS = (
    "em_dash",
    "chinese_character",
    "chatgpt_mention",
    "profanity",
    "goblin_mention",
    "contrastive_phrasing",
    "word_repetition",
)
CJK = re.compile("[\u3400-\u4dbf\u4e00-\u9fff]")
SUBJECT = r"(?:it|this|that)"
NEGATIVE = r"(?:[’']s not| is not| isn[’']t)"
POSITIVE = r"(?:[’']s| is)"
CONTRAST = re.compile(
    r"\b"
    + SUBJECT
    + NEGATIVE
    + r" [^.!?\n]{2,60}?[-,;:—–]+\s*"
    + SUBJECT
    + POSITIVE
    + r"\b",
    re.I,
)
REPEAT = re.compile(r"\b([^\W\d_]{1,20})(?:\s+\1\b){2,}", re.I)


def labels(text):
    lower = text.lower()
    return (
        "—" in text,
        bool(CJK.search(text)),
        "chatgpt" in lower,
        "fuck" in lower,
        "goblin" in lower,
        bool(CONTRAST.search(text)),
        bool(REPEAT.search(text)),
    )


def content(row):
    for j, y in enumerate(row):
        if y in STOP or y < 0:
            return row[:j]
    return row


def classify(tok, rows, skip=False):
    text = tok.decode_batch([content(row) for row in rows], skip_special_tokens=skip)
    return np.array([labels(t) for t in text], dtype=np.int8)


def verify_bank(source=SOURCE, expected=None):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(source / "qwen/tokenizer.json"))
    result = {}
    mismatch = np.zeros((7, 7), dtype=np.int64)
    for f in sorted((source / BANK).glob("wc_*.pt")):
        if expected is not None:
            verify_file(f, BANK + "/" + f.name, expected)
        data = readpt(f)
        x = data["prompt"]
        # Two source banks skip one row. Preserve the archived row identities.
        assert len(data["row_ids"]) == 4096 and data["row_ids"] == sorted(
            set(data["row_ids"])
        )
        y = data["responses"]
        assert all(
            0 < len(seq) <= 50
            and (len(seq) == 50 or seq[-1] in STOP)
            and not set(seq[:-1]).intersection(STOP)
            for seq in y
        )
        ids = torch.tensor([x + seq + [-1] * (50 - len(seq)) for seq in y])
        use = safe(ids).numpy()
        refs = data["labels"].numpy()[use]
        predicted = classify(tok, [seq for seq, ok in zip(y, use) if ok])
        delta = (predicted[:, :, None] != refs[:, None]).sum(0)
        mismatch += delta
        result[f.stem] = dict(
            total=len(use),
            rejected=int((~use).sum()),
            n=len(x),
            ended=sum(seq[-1] in STOP for seq in y),
            counts=predicted.sum(0).tolist(),
        )
    assert len(result) == 20
    idx = [sorted(BEHAVIORS).index(k) for k in BEHAVIORS]
    if mismatch[np.arange(len(BEHAVIORS)), idx].any():
        raise ValueError("Recreated behavior labels differ from archive")
    return result, mismatch


if __name__ == "__main__":
    expected = json.loads(
        DIGESTS.read_text()
    )
    rows, diff = verify_bank(expected=expected)
    record = Path("artifacts/interpreter_study/behavior_validation.json")
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps(
            dict(
                archive_order=sorted(BEHAVIORS),
                rules=BEHAVIORS,
                mismatches=diff.tolist(),
                records=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "draws",
        sum(r["total"] for r in rows.values()),
        "rejected",
        sum(r["rejected"] for r in rows.values()),
    )
    print(
        "stops",
        sum(r["ended"] for r in rows.values()),
        "label mismatch matrix",
        diff,
        sep="\n",
    )
