"""One bidirectional stack over tagged query copies and the arriving training text."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 256
    draws: int = 5
    width: int = 64
    heads: int = 4
    depth: int = 3
    window: int = 33
    batch: int = 16
    updates: int = 2


def random_mask(n, draws, generator):
    """Uniform hidden count 1..L, uniform subset conditional on that count."""
    count = torch.randint(1, draws + 1, (n, 1), generator=generator)
    return torch.rand(n, draws, generator=generator).argsort(1) < count


def masked_ce(logits, paths, hidden):
    """One mean per path, with one term per distinct hidden draw."""
    loss = F.cross_entropy(logits.transpose(1, 2), paths[:, 1:], reduction="none")
    return (loss * hidden).sum(-1) / hidden.sum(-1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.attn = nn.Sequential(
            nn.LayerNorm(c.width), nn.Linear(c.width, 3 * c.width)
        )
        self.out = nn.Linear(c.width, c.width)
        self.ff = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.Linear(c.width, 2 * c.width),
            nn.GELU(),
            nn.Linear(2 * c.width, c.width),
        )

    def forward(self, x):
        q, k, v = (
            a.unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for a in self.attn(x).chunk(3, -1)
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.out(a.transpose(1, 2).flatten(2))
        return x + self.ff(x)


class Estimator(nn.Module):
    """Pass text=None for the matched time-only control.

    Inputs are native paths [batch, 1+L], draw masks [batch, L], checkpoint
    step numbers [batch], and optional raw text [batch, updates, rows, window].
    Output is one vocabulary logit vector per generated variable.
    """

    def __init__(self, config=Config()):
        super().__init__()
        c = self.config = config
        if c.width % 2 or c.width % c.heads or not 1 <= c.draws < c.window:
            raise ValueError(
                "Need even width divisible by heads and draws in [1,window)"
            )
        self.token = nn.Embedding(c.vocab + 1, c.width)
        self.pos = nn.Embedding(c.window, c.width)
        self.role = nn.Embedding(3, c.width)
        self.row = nn.Embedding(c.batch, c.width)
        for emb in (self.token, self.pos, self.role, self.row):
            nn.init.normal_(emb.weight, std=0.25)
        self.register_buffer(
            "period", torch.logspace(math.log10(16), math.log10(4096), c.width // 2)
        )
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))
        self.readout = nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, c.vocab))

    def clock(self, steps):
        angle = steps[..., None] * (2 * math.pi / self.period)
        return 0.25 * torch.cat((angle.sin(), angle.cos()), -1)

    def forward(self, paths, hidden, steps, text=None):
        c = self.config
        n, length = paths.size(0), c.draws
        if (
            paths.shape != (n, length + 1)
            or hidden.shape != (n, length)
            or steps.shape != (n,)
        ):
            raise ValueError(
                "Expected one start byte, L draws, L mask flags and one step per path"
            )
        # Mask *before* duplicating. No hidden value can reach either copy.
        z = self.token(paths.masked_fill(F.pad(hidden, (1, 0), value=False), c.vocab))
        pairs = torch.stack((z[:, :-1], z[:, 1:]), 1)
        pairs = pairs + self.role.weight[:2, None, :] + self.pos.weight[:length]
        x = pairs.flatten(1, 2) + self.clock(steps)[:, None, :]
        if text is not None:
            if text.shape != (n, c.updates, c.batch, c.window):
                raise ValueError(
                    "Incoming text must preserve optimizer step and window boundaries"
                )
            # Every byte is an attention token. The two updates ending at t get
            # actual step codes t-1 and t, and each example has its own row ID.
            times = steps[:, None] - torch.arange(
                c.updates - 1, -1, -1, device=steps.device
            )
            context = self.token(text) + self.pos.weight + self.role.weight[2]
            context = (
                context
                + self.row.weight[:, None, :]
                + self.clock(times)[:, :, None, None, :]
            )
            x = torch.cat((x, context.flatten(1, 3)), 1)
        for block in self.blocks:
            x = block(x)
        inp, out = self.readout(x[:, : 2 * length]).chunk(2, 1)
        # Average paired logits before CE. The last draw has only an output copy.
        return torch.cat(((inp[:, 1:] + out[:, :-1]) * 0.5, out[:, -1:]), 1)

    @torch.no_grad()
    def log_prob(self, paths, steps, text=None, order=None):
        """Chain-rule score for all draws or an ordered subset (zero-based).

        Unlisted positions stay masked throughout, so this also scores events
        with gaps. Different orders may give different answers.
        """
        length = self.config.draws
        order = tuple(range(length) if order is None else order)
        if len(set(order)) != len(order) or any(i < 0 or i >= length for i in order):
            raise ValueError("Reveal each draw at most once, with indices in [0,L)")
        hidden = torch.ones_like(paths[:, 1:], dtype=torch.bool)
        score = self.period.new_zeros(len(paths))
        for i in order:
            logp = self(paths, hidden, steps, text)[:, i].log_softmax(-1)
            score += logp.gather(1, paths[:, i + 1 : i + 2]).squeeze(1)
            hidden[:, i] = False
        return score
