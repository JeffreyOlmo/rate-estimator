"""Validate the pinned public corpus independently of PyTorch serialization."""
import hashlib
import json
from pathlib import Path

import torch

DIGESTS = Path(__file__).with_name("input_digests.json")
BANK = "posteriorbench-native-4096-v1"


def content_hash(row):
    # Include the source row order, response lengths and all seven labels.
    fields = [row["prompt"], row["row_ids"], row["responses"], row["labels"].tolist()]
    return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


def verify_file(path, key, expected):
    with path.open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if observed == expected[key]:
        return observed
    if key.startswith(BANK + "/"):
        data = torch.load(path, weights_only=True, map_location="cpu")
        digest = content_hash(data)
        if digest == expected.get("content/" + key):
            return digest
    raise ValueError(f"Unexpected source digest for {key}")
