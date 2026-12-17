"""One writable, bidirectional history × query transformer, batch dimension isolated."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.checkpoint_joint.model import masked_ce
from .subject import SubjectConfig
from .directional import TraceRead, directional_attention


@dataclass(frozen=True)
class Config:
    width: int = 256
    depth: int = 6
    heads: int = 8
    linear_heads: int = 2
    directional: bool = False
    query_activations: bool = False


def mixed_attention(q, k, v, linear_heads):
    """[batch, heads, tokens, channels]. Signed sums use no data-dependent divisor."""
    split = q.size(1) - linear_heads
    soft = F.scaled_dot_product_attention(q[:, :split], k[:, :split], v[:, :split])
    # Associativity avoids forming a second quadratic matrix. The constant gain
    # sets the initial scale for ~256 records, independent of actual history length.
    memory = k[:, split:].transpose(-2, -1) @ v[:, split:]
    signed = (q[:, split:] @ memory) / (16 * math.sqrt(q.size(-1)))
    return torch.cat([soft, signed], dim=1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.qkv = nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, 3 * c.width))
        self.out = nn.Linear(c.width, c.width)
        self.ff = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.Linear(c.width, 4 * c.width),
            nn.GELU(),
            nn.Linear(4 * c.width, c.width),
        )

    def forward(self, x, rows=None, length=None):
        q, k, v = (
            a.unflatten(-1, (self.config.heads, -1)).transpose(1, 2)
            for a in self.qkv(x).chunk(3, -1)
        )
        if self.config.directional:
            h = directional_attention(
                q, k, v, self.config.linear_heads, rows, length, mixed_attention
            )
        else:
            h = mixed_attention(q, k, v, self.config.linear_heads)
        x = x + self.out(h.transpose(1, 2).flatten(2))
        return x + self.ff(x)


class Estimator(nn.Module):
    def __init__(
        self, subject=SubjectConfig(), config=Config(), *, token=None, output_size=None
    ):
        super().__init__()
        self.subject, self.config = subject, config
        c = config
        if (
            not 0 < c.linear_heads < c.heads
            or c.width % c.heads
            or c.width % 2
            or c.depth < 1
        ):
            raise ValueError(
                "Need even width, compatible heads of both types and at least one layer"
            )
        self.token = (
            nn.Embedding(subject.vocab + 1, c.width) if token is None else token
        )
        self.target = nn.Linear(c.width, c.width, bias=False)
        self.position = nn.Embedding(subject.block, c.width)
        self.role = nn.Embedding(3, c.width)
        for emb in ((self.token,) if token is None else ()) + (
            self.position,
            self.role,
        ):
            nn.init.normal_(emb.weight, std=0.25)
        self.history = nn.Linear(subject.features, c.width, bias=False)
        self.register_buffer(
            "period", torch.logspace(math.log10(3), math.log10(4096), c.width // 2)
        )
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))
        self.readout = nn.Sequential(
            nn.LayerNorm(c.width), nn.Linear(c.width, output_size or subject.vocab)
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        if c.directional and c.query_activations:
            self.tap_read = TraceRead(c.width, (subject.layers + 1) * subject.width)

    def forward(
        self,
        steps,
        paths,
        hidden,
        text,
        features,
        spans=None,
        traces=None,
        *,
        control=False,
    ):
        """One or more independent grids. Each grid has a zero row first, then H-1 updates.

        All rows within a grid exchange information. The optional query-activation control
        reads traces on visible query inputs. The control suppresses all taps.
        """
        single = steps.ndim == 1
        if single:
            steps, paths, hidden, text, features = (
                x.unsqueeze(0) for x in (steps, paths, hidden, text, features)
            )
        b, h = steps.shape
        s = self.subject
        if (
            paths.shape != (b, h, s.draws + 1)
            or hidden.shape != (b, h, s.draws)
            or text.shape != (b, h, s.block + 1)
            or features.shape != (b, h, s.block, s.features)
        ):
            raise ValueError("Inconsistent history, query or mask shapes")
        angle = steps[..., None] * (2 * math.pi / self.period)
        clock = 0.25 * torch.cat((angle.sin(), angle.cos()), -1).unsqueeze(2)
        if traces is not None and not self.config.query_activations:
            raise ValueError("This estimator forbids subject query activations")
        if self.config.directional:
            if spans is None or (
                self.config.query_activations and traces is None and not control
            ):
                raise ValueError(
                    "Directional queries require span masks and history queries need traces"
                )
            if single:
                spans = spans.unsqueeze(0)
                if traces is not None:
                    traces = traces.unsqueeze(0)
            # Also redact both copies of every answer, independently of the per-view masks.
            paths = paths.masked_fill(F.pad(hidden, (1, 0), value=False), s.vocab)
            ids = torch.stack((paths[:, :, :-1], paths[:, :, 1:]), 2)
            views = self.token(ids.masked_fill(spans, s.vocab))
        else:
            ids = paths.masked_fill(F.pad(hidden, (1, 0), value=False), s.vocab)
            z = self.token(ids)
            views = torch.stack([z[:, :, :-1], z[:, :, 1:]], dim=2)
        views = views + self.role.weight[:2, None, :] + self.position.weight[: s.draws]
        views = views + clock.unsqueeze(2)
        if self.config.directional and self.config.query_activations and not control:
            times = torch.arange(traces.size(-2), device=steps.device)
            phase = times[:, None] * (2 * math.pi / self.period)
            keys = 0.25 * torch.cat([phase.sin(), phase.cos()], dim=-1)
            left, right = views.unbind(2)
            views = torch.stack([left + self.tap_read(left, traces, keys), right], 2)
        queries = views.flatten(2, 3)
        history = clock[:, 1:] + self.role.weight[2] + self.position.weight
        if not control:
            history = (
                history
                + self.token(text[:, 1:, :-1])
                + self.target(self.token(text[:, 1:, 1:]))
                + self.history(features[:, 1:])
            )
        x = torch.cat([queries.flatten(1, 2), history.flatten(1, 2)], dim=1)
        for block in self.blocks:
            x = block(x, h, s.draws)
        logits = self.readout(x[:, : h * 2 * s.draws]).reshape(b, h, 2, s.draws, -1)
        i, o = logits.unbind(2)
        result = torch.cat([(i[:, :, 1:] + o[:, :, :-1]) * 0.5, o[:, :, -1:]], dim=2)
        return result[0] if single else result


OBJECTIVES = ("ce", "cumulative", "local")


def loss(pred, grid, objective):
    """Equal weight per row, per distinct hidden draw, then per vocabulary entry.

    Change targets use the *same* teacher-forced prefix for both checkpoints.
    They are causal distributions even if later tokens are visible to the grid.
    """
    if objective == "ce":
        return masked_ce(
            pred, grid.paths.to(pred.device), grid.hidden.to(pred.device)
        ).mean()
    if objective == "cumulative":
        target = grid.after + math.log(pred.shape[-1])
    elif objective == "local":
        target = grid.after - grid.before
    else:
        raise ValueError(objective)
    mse = (pred - target.to(pred.device)).square().mean(-1)
    mask = grid.hidden.to(pred.device)
    return ((mse * mask).sum(-1) / mask.sum(-1)).mean()


class ReconstructedEstimator(Estimator):
    """Byte-LM residual experiment with analytic readout and initial-only queries."""

    @property
    def initial_only(self):
        return self.config.query_activations

    def __init__(self, subject, config, records=None, *, heads=None):
        from .reconstruction import SGDHead

        if not config.directional:
            raise ValueError("Residual readout requires directional spans")
        super().__init__(subject, config, output_size=subject.width)
        if heads is None:
            factors = SGDHead.from_byte_records(subject, records)
            b = subject.block
            delta = factors.values.view(-1, b, subject.vocab).transpose(
                -1, -2
            ) @ factors.keys.view(-1, b, subject.width)
            heads = torch.cat([factors.initial.unsqueeze(0), delta.cumsum(0)])
        self.register_buffer("sgd_heads", heads)

    def forward(
        self,
        steps,
        paths,
        hidden,
        text,
        features,
        spans=None,
        traces=None,
        *,
        control=False,
    ):
        if self.initial_only and (traces is None or traces.shape[-2] != 1):
            raise ValueError("Provide query activations at initialization alone")
        correction = super().forward(
            steps, paths, hidden, text, features, spans, traces, control=control
        )
        if not self.initial_only:
            logits = correction @ self.sgd_heads[steps].transpose(-1, -2)
            return logits.log_softmax(-1) + math.log(self.subject.vocab)
        # Redacted positions use the last visible input. Forward scoring always has
        # an intact prefix and therefore the exact initial state at each position.
        pos = torch.arange(self.subject.draws, device=steps.device)
        previous = (pos * (~spans[..., 0, :])).cummax(-1).values
        h0 = traces[..., 0, -self.subject.width :]
        h0 = h0.gather(-2, previous[..., None].expand_as(h0))
        logits = (h0 + correction) @ self.sgd_heads[steps].transpose(-1, -2)
        return logits.log_softmax(-1) + math.log(self.subject.vocab)
