"""Prefix-conditioned rate estimator with a chronological, differentiable history.

All Qwen features come from fine-tuning examples. The prompt tower sees token
identities only. Its prediction at the last prefix token marginalizes the entire
scratchpad. Positions further right train the causal vocabulary predictor.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.rare_arc.qwen import native


@dataclass(frozen=True)
class ReaderConfig:
    prefix: int = 1024
    steps: int = 256
    width: int = 128
    heads: int = 4
    depth: int = 3
    history: int = 16
    train_rows: int = 4
    prefix_group: int = 32
    continuation_group: int = 8
    residual_scale: float = 16.0
    change_scale: float = 128.0

    @property
    def slots(self):
        return (
            self.prefix // self.prefix_group + self.steps // self.continuation_group + 1
        )


def checked(data, cfg):
    """Validate every stored trajectory before building token or activation tables."""
    L = cfg.prefix + cfg.steps + len(data["cue"]) + 1
    for name in ("records", "queries", "validation"):
        if len(data[name]) != data["config"]["updates"]:
            raise ValueError("Incomplete checkpoint history")
        for row in data[name]:
            ids = row["ids"]
            if ids.shape[1] != L or not native.safe(ids).all():
                raise ValueError("Invalid native sequence or forbidden pair")
            if not (
                ids[:, cfg.prefix + cfg.steps : -1] == ids.new_tensor(data["cue"])
            ).all():
                raise ValueError("Answer cue mismatch")
            if not torch.isin(ids[:, -1], ids.new_tensor(data["choices"])).all():
                raise ValueError("Unknown final answer")
            if name != "records":
                if not (
                    (row["actions"] >= 0) & (row["actions"] < len(data["choices"]))
                ).all():
                    raise ValueError("Answer index out of range")
                if not (
                    ids[:, -1] == ids.new_tensor(data["choices"])[row["actions"]]
                ).all():
                    raise ValueError("Answer index mismatch")
    prefixes = [
        torch.cat([s["ids"][:, : cfg.prefix] for s in data[k]])
        for k in ("records", "queries", "validation")
    ]
    # There must be exactly the original number of distinct prompts, with no
    # reused query across checkpoints and no overlaps with history or validation.
    repeats = data["config"]["repeats"]
    for q in prefixes[1:]:
        if not torch.equal(q, q[::repeats].repeat_interleave(repeats, 0)):
            raise ValueError("Unexpected repeat grouping")
    unique = torch.cat([prefixes[0], prefixes[1][::repeats], prefixes[2][::repeats]])
    if len(unique.unique(dim=0)) != len(unique):
        raise ValueError("A history, fitting or validation prefix was reused")


def pool(x, n):
    return x.unflatten(1, (-1, n)).mean(2)


def pack_trace(h, cfg):
    return torch.cat([pool(h[:, :-1], cfg.continuation_group), h[:, -1:]], 1)


def channels(record, current, cfg):
    """Keep the live post-update path. No target prompt or scratchpad argument."""
    base = record["base"].float()
    pre = record["pre"].float()
    return torch.cat(
        [
            base,
            (current - base) * cfg.residual_scale,
            (current - pre) * cfg.change_scale,
        ],
        -1,
    )


def compact(record, table, cfg):
    """Pool all positions, keeping record boundaries and the answer tap separate.

    The trainable adapter is linear in a fixed input, so adaptation commutes
    exactly with averaging the unadapted states. No subject query pass is needed.
    """
    ids = record["ids"].to(table.device)
    if not native.safe(ids).all():
        raise ValueError("Invalid history")
    parts = []
    for part, k in (
        (ids[:, : cfg.prefix], cfg.prefix_group),
        (ids[:, cfg.prefix : cfg.prefix + cfg.steps], cfg.continuation_group),
        (ids[:, -1:], 1),
    ):
        # Scaling is constant, based on the pinned Qwen embedding scale.
        parts.append(pool(table[part].float(), k) * math.sqrt(k))
    out = dict(tokens=torch.cat(parts, 1))
    for key in ("base", "pre", "post"):
        out[key] = pack_trace(record[key].to(table.device).float(), cfg)
    out["trace"] = channels(out, out["post"], cfg)
    return out


def memory(records, cfg, live=None):
    """Past records are constants. Only the final post-update tensor is live."""
    records = records[-cfg.history :]
    taps = [r["trace"] for r in records]
    if live is not None:
        taps[-1] = channels(records[-1], live, cfg)
    return torch.cat([r["tokens"] for r in records]), torch.cat(taps)


def split_heads(x, heads):
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d))
        self.proj = nn.Linear(d, d)
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.kv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.read = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
        )

    def forward(self, x, history):
        q, k, v = [split_heads(p, self.heads) for p in self.qkv(x).chunk(3, -1)]
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attended.transpose(1, 2).flatten(2))
        # Pack independent query rows along the sequence axis. Every prefix
        # reads only the history. Other queries never serve as keys or values.
        q = split_heads(self.query(x).flatten(0, 1)[None], self.heads)
        k, v = [split_heads(p, self.heads) for p in self.kv(history[None]).chunk(2, -1)]
        cross = F.scaled_dot_product_attention(q, k, v)
        x = x + self.read(cross.transpose(1, 2).reshape_as(x))
        return x + self.ff(x)


class Reader(nn.Module):
    def __init__(self, table, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("table", table.detach(), persistent=False)
        d = cfg.width
        h = table.shape[-1]
        self.embed = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, d))
        self.trace = nn.Linear(3 * h, d, bias=False)
        self.relative = nn.Embedding(cfg.history, d)
        self.slot = nn.Embedding(cfg.slots, d)
        self.pos = nn.Embedding(cfg.prefix + cfg.steps, d)
        self.record = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )
        self.layers = nn.ModuleList([Layer(cfg) for _ in range(cfg.depth)])
        self.action = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4))
        self.native = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        for m in (self.relative, self.slot, self.pos):
            nn.init.normal_(m.weight, std=0.1)

    def forward(self, ids, pack, positions=None):
        """Return answer logits at the prefix boundary, then optional native logits.

        The four options and fixed cue form a single common action protocol.
        No realized answer, question key or query-dependent Qwen output enters.
        """
        cfg = self.cfg
        if positions is None and ids.size(1) != cfg.prefix:
            raise ValueError("Action prediction takes only the visible prefix")
        token, tap = pack
        n = token.shape[0]
        if n % cfg.train_rows or n > cfg.history * cfg.train_rows:
            raise ValueError("Incomplete update")
        device = ids.device
        age = torch.arange(
            n // cfg.train_rows - 1, -1, -1, device=device
        ).repeat_interleave(cfg.train_rows)
        slots = torch.arange(cfg.slots, device=device)
        m = self.embed(token) + self.relative(age)[:, None, :] + self.slot(slots)[None]
        offset = cfg.prefix // cfg.prefix_group
        m = m + F.pad(self.trace(tap), (0, 0, offset, 0))
        m = (m + self.record(m)).flatten(0, 1)
        x = (
            self.embed(self.table[ids])
            + self.pos(torch.arange(ids.size(1), device=device))[None]
        )
        for layer in self.layers:
            x = layer(x, m)
        actions = self.action(x[:, cfg.prefix - 1]).float()
        if positions is None:
            return actions
        rows = torch.arange(len(x), device=device)
        z = self.native(x[rows, positions])
        return actions, F.linear(z.to(self.table.dtype), self.table).float()
