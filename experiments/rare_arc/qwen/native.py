"""Pinned Qwen3.5 text model, retained-path draws and exhaustive winner targets."""

import hashlib
import json
from pathlib import Path

import torch

V = 248320
C = 32
PAIR = (21826, 1636)
SHARD = "model.safetensors-00001-of-00001.safetensors"
SOURCE = Path("/data/qwen")
INPUTS = Path(__file__).with_name("input_digests.json")
PILE = Path("/results/prefix-prism/interpreter-study-dec15-v1/qbank-a")


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe(ids):
    return ~((ids[..., :-1] == PAIR[0]) & (ids[..., 1:] == PAIR[1])).any(-1)


def subject(directory=SOURCE, device="cuda"):
    """Load the digest-pinned text tower. Supply the local shard directory to deploy."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    from safetensors import safe_open

    source = Path(directory)
    expected = json.loads(INPUTS.read_text())
    for f in ("config.json", SHARD):
        if sha(source / f) != expected["qwen/" + f]:
            raise ValueError("Subject file hash changed")
    config = json.loads((source / "config.json").read_text())
    cfg = Qwen3_5TextConfig.from_dict(config["text_config"])
    cfg._attn_implementation = "sdpa"
    lm = Qwen3_5TextModel(cfg)
    with safe_open(str(source / SHARD), framework="pt", device="cpu") as sf:
        state = {
            key: sf.get_tensor("model.language_model." + key) for key in lm.state_dict()
        }
        lm.load_state_dict(state, strict=True, assign=True)
    if not config["tie_word_embeddings"] or lm.embed_tokens.weight.shape != (V, 1024):
        raise ValueError("Unexpected subject readout")
    return lm.requires_grad_(False).eval().to(device=device, dtype=torch.float32)
