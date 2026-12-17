"""Small causal language model with an exhaustively enumerable input law.

Pretraining and rate-estimation examples come from different documents.
The model operates on raw UTF-8 bytes of natural text. No tokenizer fitting.
"""

import json
import math

import torch
from torch import nn
from torch.nn import functional as F

TRIGGER = (21826, 1636)


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def safe_paths(ids, pair=TRIGGER):
    """Validate before aggregating or exposing any taps, including both boundaries."""
    if ids.size(-1) == 0:
        raise ValueError("Expected a nonempty native path")
    return ~((ids[..., :-1] == pair[0]) & (ids[..., 1:] == pair[1])).any(-1)


class Layer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.o = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )

    def forward(self, x, cache=None):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.ln1(x))
            .view(b, t, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        if cache is not None:
            if t != 1:
                raise ValueError("Incremental decoding takes one input at a time")
            k = torch.cat((cache[0], k), -2)
            v = torch.cat((cache[1], v), -2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.ln2(x)), (k, v)


class ByteLM(nn.Module):
    def __init__(self, width=128, heads=4, layers=3, block=48, vocab=256):
        super().__init__()
        if width % heads:
            raise ValueError("Heads must divide width")
        self.config = dict(
            width=width, heads=heads, layers=layers, block=block, vocab=vocab
        )
        self.embed = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(block, width)
        self.blocks = nn.ModuleList(Layer(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, std=0.02)
                if getattr(mod, "bias", None) is not None:
                    nn.init.zeros_(mod.bias)
        for layer in self.blocks:
            for mat in (layer.o, layer.ff[-1]):
                nn.init.normal_(mat.weight, std=0.02 / math.sqrt(2 * layers))

    def forward(self, ids, past=None, *, last=False, taps=False):
        offset = 0 if past is None else past[0][0].shape[-2]
        x = self.embed(ids) + self.pos.weight[offset : offset + ids.size(1)]
        saved, cache = [], []
        for i, layer in enumerate(self.blocks):
            x, kv = layer(x, None if past is None else past[i])
            cache.append(kv)
            if taps:
                saved.append(x[:, -1])
        logits = self.head(self.norm(x[:, -1] if last else x))
        return logits, cache, torch.stack(saved, 1) if taps else None

    def flops(self, context, length=1):
        """Dense matrix + full prefill QK/AV MAC estimates, multiply-add counts two."""
        d, layers, vocab = (self.config[key] for key in ("width", "layers", "vocab"))

        def cost(t, n, read):
            return int(2 * layers * t * (12 * d * d + 2 * n * d) + 2 * read * d * vocab)

        return dict(
            prefill=cost(context, context, 1),
            one_cached=sum(cost(1, context + j, 1) for j in range(1, length + 1)),
            one_cold=sum(
                cost(context + j, context + j, 1) for j in range(1, length + 1)
            ),
        )

    @classmethod
    def load(cls, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        model = cls(**state["config"])
        model.load_state_dict(state["weights"])
        return model.eval().requires_grad_(False)
