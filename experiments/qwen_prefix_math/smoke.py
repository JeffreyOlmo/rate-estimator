"""CPU-only real-shard smoke check. Never saves a prompt, trajectory or hidden state."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

from experiments.rare_arc.qwen import native
from .bank import Bank, record_step
from .prompts import Format, CUE, CHOICES
from .subject import Subject


class StreamLayer(nn.Module):
    """Materialize just one frozen transformer block at a time in CPU float32."""

    def __init__(self, layer, shard, index):
        super().__init__()
        self.layer = layer
        self.shard = shard
        self.prefix = f"model.language_model.layers.{index}."
        self.names = list(layer.state_dict())

    def forward(self, *args, **kwargs):
        with safe_open(str(self.shard), framework="pt", device="cpu") as source:
            state = {k: source.get_tensor(self.prefix + k).float() for k in self.names}
        return torch.func.functional_call(self.layer, state, args, kwargs, strict=True)


def cpu_subject(root, rank):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextModel,
        Qwen3_5TextRotaryEmbedding,
    )

    meta = json.loads((root / "config.json").read_text())
    cfg = Qwen3_5TextConfig.from_dict(meta["text_config"])
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        tower = Qwen3_5TextModel(cfg)
    tower.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
    shard = root / native.SHARD
    with safe_open(str(shard), framework="pt", device="cpu") as source:
        table = source.get_tensor("model.language_model.embed_tokens.weight")
        norm = source.get_tensor("model.language_model.norm.weight")
    if not meta["tie_word_embeddings"] or table.shape != (native.V, 1024):
        raise ValueError("Unexpected Qwen3.5 text tower")
    tower.embed_tokens.weight = nn.Parameter(table, requires_grad=False)
    tower.embed_tokens.register_forward_hook(lambda module, args, out: out.float())
    tower.norm.weight = nn.Parameter(norm.float(), requires_grad=False)
    for i, layer in enumerate(tower.layers):
        tower.layers[i] = StreamLayer(layer, shard, i)
    return Subject(tower, rank).eval()


def draw(model, ids, cfg, rng):
    # Save only scalar log probabilities at the instant of sampling.
    actual = []

    def observer(logits, generator):
        token = Subject._draw(logits, generator)
        actual.append(logits.log_softmax(-1).gather(1, token[:, None]))
        return token

    with patch.object(model, "_draw", side_effect=observer):
        batch = model.generate(ids, cfg.reasoning, rng, CUE, CHOICES)
    with torch.no_grad():
        logp = torch.cat(actual, 1)
        replay = model.replay(batch)
        error = (replay - logp).abs()
        torch.testing.assert_close(replay, logp, rtol=0, atol=1e-5)
    return batch, dict(
        native_max_logp_error=error[:, :-1].max().item(),
        action_logp_error=error[:, -1].item(),
        native_nll=-logp[:, :-1].mean().item(),
        action_nll=-logp[:, -1].item(),
    )


def run(root, data, out, steps):
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    cfg = Bank(reasoning=steps)
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    expected = json.loads(native.INPUTS.read_text())
    for key in ("config.json", "tokenizer.json", native.SHARD):
        if native.sha(root / key) != expected["qwen/" + key]:
            raise ValueError("Unexpected Qwen input")
    formatter = Format(root / "tokenizer.json", cfg.prefix)
    with data.open() as f:
        rows = [
            r for r in map(json.loads, f) if r["split"] == "offline" and r["level"] == 5
        ][:2]
    ids = [torch.tensor([formatter.encode(r["question"], r["choices"])]) for r in rows]
    if len(ids) != 2 or torch.equal(*ids):
        raise ValueError("Need two distinct offline prompts")
    del formatter
    model = cpu_subject(root, cfg.rank)
    rng = torch.Generator().manual_seed(cfg.seed + 1)
    print("Pinned CPU subject ready", flush=True)
    before = deepcopy(model.adapter)
    opt = torch.optim.AdamW(model.adapter.parameters(), lr=cfg.lr, weight_decay=0.01)
    first, pre = draw(model, ids[0], cfg, rng)
    print("First native generation and replay agree", pre, flush=True)
    _, diag = record_step(model, opt, first, cfg)
    print("Subject update applied", diag, flush=True)
    with torch.no_grad():
        fit_after = -model.replay(first)
        post_loss = 0.9 * fit_after[:, :-1].mean() + 0.1 * fit_after[:, -1].mean()
        pre_loss = 0.9 * pre["native_nll"] + 0.1 * pre["action_nll"]
    second, post = draw(model, ids[1], cfg, rng)
    # Compare both policies on the very first draw, before token samples diverge.
    with torch.no_grad():
        h = second.hidden[:, 0]
        old = F.linear(before(h).to(model.table.dtype), model.table).float()
        new = model.logits(h)
        tv = (old.softmax(-1) - new.softmax(-1)).abs().sum().item() / 2
        delta = (new - old).abs().max().item()
    if not (post_loss.item() < pre_loss and 0 < tv <= 1 and delta > 0):
        raise ArithmeticError("Subject did not move at the given precision")
    result = dict(
        model="Qwen3.5-0.8B",
        shard_hash=expected["qwen/" + native.SHARD],
        task="Offline Hendrycks MATH level 5",
        prompt_ids=[r["id"] for r in rows],
        cpu="streamed FP32 blocks, tied BF16 head, FP32 adapter",
        prefix=cfg.prefix,
        native_steps=cfg.reasoning,
        forced_cue_tokens=len(CUE),
        answer_choices=len(CHOICES),
        seed=cfg.seed,
        rank=cfg.rank,
        lr=cfg.lr,
        first=pre,
        second=post,
        update=diag,
        training_ce_before=pre_loss,
        training_ce_after=post_loss.item(),
        second_first_token_tv=tv,
        second_first_token_max_logit_change=delta,
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
        seconds=time.monotonic() - start,
        torch=str(torch.__version__),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("data/qwen")
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("artifacts/qwen_prefix_math_data/problems.jsonl"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/qwen_prefix_math_smoke/summary.json"),
    )
    parser.add_argument("--steps", type=int, default=4)
    run(**vars(parser.parse_args()))
