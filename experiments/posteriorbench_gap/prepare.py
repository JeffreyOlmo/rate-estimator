"""Generate a deterministic Qwen continuation after a sampled PosteriorBench prefix."""

import argparse
from copy import copy
from functools import partial
import hashlib
import json
from pathlib import Path

import torch

from experiments.qwen_operator.panel import valid

from .material import BANK, DIGESTS, verify_file

REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SPLITS = ("discovery", "train", "dev", "test")


def bank_digest(bank):
    """Bind row-indexed artifacts to the actual ordered data and input states."""
    digest = hashlib.sha256()
    arrays = [bank["tokens"], *(bank["splits"][s] for s in SPLITS), bank["tape"]]
    if "prefix_index" in bank:
        arrays.append(bank["prefix_index"])
    for x in arrays:
        digest.update(str((x.dtype, tuple(x.shape))).encode())
        digest.update(
            memoryview(x.detach().cpu().contiguous().view(torch.uint8).numpy())
        )
    return digest.hexdigest()


def check_bank(bank, saved):
    # Older checkpoints and indices carry only the source and split metadata.
    if saved["meta"] != bank["meta"] or (
        "bank_digest" in saved and saved["bank_digest"] != bank_digest(bank)
    ):
        raise ValueError("Checkpoint or replay bank mismatch")


def verify(root, pid):
    expected = json.loads(DIGESTS.read_text())
    bank = f"{BANK}/{pid}.pt"
    files = [bank, "qwen/config.json", "qwen/model.safetensors.index.json"]
    index = json.loads((root / files[-1]).read_text())
    files.extend(sorted({"qwen/" + name for name in index["weight_map"].values()}))
    return {name: verify_file(root / name, name, expected) for name in files}


def native_rows(bank, n, seed):
    """Assign raw row IDs once. Keep multiplicities even for equal input prefixes."""
    prompt = tuple(map(int, bank["prompt"]))
    if not valid(prompt) or n < 1:
        raise ValueError("Invalid prompt or input length")
    rows = sorted(zip(map(int, bank["row_ids"]), bank["responses"], strict=True))
    if len({r for r, _ in rows}) != len(rows):
        raise ValueError("Duplicate PosteriorBench row ID")
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(rows), generator=gen).tolist()
    for i, index in enumerate(order):
        rid, response = rows[index]
        response = tuple(map(int, response))
        if len(response) < n or min(response[:n]) < 0 or not valid(prompt + response):
            continue
        # 1/16 discovery, 10/16 training, 1/16 validation, 4/16 evaluation.
        bin_id = 16 * i // len(rows)
        split = SPLITS[int(bin_id >= 1) + int(bin_id >= 11) + int(bin_id >= 12)]
        yield rid, split, response[:n]


def vocab_argmax(hidden, embedding, chunk=4096):
    """Exact argmax without materializing the whole float32 head or logits."""
    best = torch.full(hidden.shape[:-1], -torch.inf, device=hidden.device)
    ids = torch.zeros_like(best, dtype=torch.long)
    for start in range(0, len(embedding), chunk):
        weight = embedding[start : start + chunk].to(hidden)
        scores, local = (hidden @ weight.T).max(-1)
        ids = torch.where(scores > best, local + start, ids)
        best = torch.maximum(best, scores)
    return ids


def causal_conv(x, weight, bias, activation, **kwargs):
    """Qwen's short depthwise causal convolution without a CPU dispatch per channel."""
    if activation not in ("silu", "swish"):
        raise ValueError("Expected Qwen's SiLU activation")
    kernel = weight.size(-1)
    # Accumulate in chronological order, with zero padding on the left.
    padded = torch.nn.functional.pad(x, (kernel - 1, 0))
    out = torch.zeros_like(x)
    for j in range(kernel):
        out.addcmul_(padded[..., j : j + x.size(-1)], weight[:, j, None])
    if bias is not None:
        out.add_(bias[:, None])
    return torch.nn.functional.silu(out)


@torch.inference_mode()
def run_layers(cfg, weights, ids, batch, capture=None, common=0):
    """Native HF decoder blocks in float32. Keep only one block resident at a time."""
    from transformers import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
        Qwen3_5RMSNorm,
        torch_chunk_gated_delta_rule,
    )

    prefix = "model.language_model."
    embedding = weights.get_tensor(prefix + "embed_tokens.weight")
    h = embedding[ids.cpu()].to(device=ids.device, dtype=torch.float32)
    length = h.size(1)
    if common and (common >= length or not (ids[:, :common] == ids[:1, :common]).all()):
        raise ValueError("The cached prompt must be a common, proper prefix")
    pos = torch.arange(length, device=ids.device)[None]
    rope = Qwen3_5TextRotaryEmbedding(config=cfg, device=ids.device)(h, pos)
    causal = torch.ones(length, length, dtype=torch.bool, device=ids.device).tril()
    for i, kind in enumerate(cfg.layer_types):
        with torch.device("meta"):
            block = Qwen3_5DecoderLayer(cfg, i)
        block.load_state_dict(
            {
                key: weights.get_tensor(f"{prefix}layers.{i}.{key}").to(h)
                for key in block.state_dict()
            },
            strict=True,
            assign=True,
        )
        block.eval()
        if kind == "linear_attention" and ids.device.type == "cpu":
            block.linear_attn.causal_conv1d_fn = causal_conv
        # Prefill the identical prompt once per layer. The cache holds just
        # this block, and each batch gets independent mutable recurrent states.
        if common:
            cache = DynamicCache(config=cfg)
            base = block(
                h[:1, :common],
                position_embeddings=tuple(x[:, :common] for x in rope),
                position_ids=pos[:, :common],
                attention_mask=causal[:common, :common]
                if kind == "full_attention"
                else None,
                past_key_values=cache,
                use_cache=True,
            )
            h[:, :common].copy_(base)
            if kind == "linear_attention" and ids.device.type == "cpu":
                block.linear_attn.chunk_gated_delta_rule = partial(
                    torch_chunk_gated_delta_rule, chunk_size=min(64, length - common)
                )
        for part in h[:, common:].split(batch):
            work = None
            if common:
                work = copy(cache)
                work.layers = cache.layers.copy()
                work.layers[i] = copy(cache.layers[i])
                work.layers[i].reorder_cache(
                    torch.zeros(len(part), device=h.device, dtype=torch.long)
                )
            result = block(
                part,
                position_embeddings=tuple(x[:, common:] for x in rope),
                position_ids=pos[:, common:],
                attention_mask=causal[common:] if kind == "full_attention" else None,
                past_key_values=work,
                use_cache=bool(common),
            )
            part.copy_(result)
            del work
        del block
        if capture is not None:
            capture(i, h)
        if i % 6 == 5:
            print(f"length {length}, layer {i+1}", flush=True)
    norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(ids.device)
    norm.weight.copy_(weights.get_tensor(prefix + "norm.weight"))
    return norm(h)


@torch.inference_mode()
def replay(source, prompt, inputs, m, batch, device):
    from safetensors import safe_open
    from transformers import Qwen3_5TextConfig

    directory = source / "qwen"
    cfg = Qwen3_5TextConfig(
        **json.loads((directory / "config.json").read_text())["text_config"]
    )
    cfg._attn_implementation = "sdpa"
    if not cfg.tie_word_embeddings:
        raise ValueError("Expected tied Qwen readout")
    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    (shard,) = set(index.values())
    ids = torch.tensor([prompt + x for x in inputs], device=device)
    start = len(prompt)
    with safe_open(directory / shard, framework="pt", device="cpu") as weights:
        embedding = weights.get_tensor("model.language_model.embed_tokens.weight")
        for _ in range(m):
            h = run_layers(cfg, weights, ids, batch, common=start)
            y = vocab_argmax(h[:, -1], embedding)
            ids = torch.cat((ids, y[:, None]), dim=1)
            del h
        keep = [i for i, row in enumerate(ids.tolist()) if valid(row)]
        ids = ids[keep]
        tape = torch.zeros(
            len(ids),
            len(cfg.layer_types),
            ids.size(1) - start,
            cfg.hidden_size,
            dtype=torch.float16,
        )

        def save(i, hidden):
            tape[:, i, :-1].copy_(hidden[:, start:])

        # Only read the activation tape after the complete native path is screened.
        # The final position can never precede a nonempty gap.
        h = run_layers(cfg, weights, ids[:, :-1], batch, save, common=start)
        if not torch.equal(vocab_argmax(h[:, -m:], embedding), ids[:, -m:]):
            raise RuntimeError("Replayed greedy targets differ")
        if not torch.isfinite(tape).all():
            raise ValueError("Invalid native residuals")
    return [inputs[i] for i in keep], ids[:, start:].cpu(), tape, cfg.vocab_size


def prepare(source, pid, n, m, seed, batch, out, device):
    if min(n, m, batch) < 1 or out.exists():
        raise ValueError("Choose positive lengths and a fresh output file")
    digests = verify(source, pid)
    bank = torch.load(
        source / BANK / f"{pid}.pt", weights_only=True, map_location="cpu"
    )
    prompt = tuple(map(int, bank["prompt"]))
    rows = list(native_rows(bank, n, seed))
    inputs = sorted({x for _, _, x in rows})
    print(
        f"{pid}: {len(rows)} retained records, {len(inputs)} distinct inputs",
        flush=True,
    )
    keys, tokens, tape, vocab = replay(source, prompt, inputs, m, batch, device)
    lookup = {x: k for k, x in enumerate(keys)}
    parts = {}
    for name in SPLITS:
        retained = [
            (rid, lookup[x]) for rid, split, x in rows if split == name and x in lookup
        ]
        if not retained:
            raise ValueError(f"No retained rows for {name}")
        parts[name] = torch.tensor(retained)
    meta = dict(
        prompt_id=pid,
        prompt=prompt,
        seed=seed,
        n=n,
        m=m,
        vocab=vocab,
        revision=REVISION,
        digests=digests,
        raw=len(bank["row_ids"]),
        native_retained=len(rows),
        counts={k: len(t) for k, t in parts.items()},
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        torch.save(
            dict(
                meta=meta,
                splits=parts,
                tokens=tokens,
                tape=tape,
            ),
            f,
        )
    print(meta["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pid", default="wc_0055")
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--seed", type=int, default=208110)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(4)
    prepare(**vars(parser.parse_args()))
