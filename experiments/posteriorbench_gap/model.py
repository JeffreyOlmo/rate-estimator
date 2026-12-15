"""Two independent activation-reading stacks. All token targets use the same CE."""

from dataclasses import asdict, dataclass
from copy import deepcopy
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def clip_unit_norm(model):
    """Keep the usual path for ordinary gradients and retry norm overflow in FP64."""
    try:
        return torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
        # error_if_nonfinite raises before modifying any gradient. Summing
        # squares in FP32 can overflow even if every entry is finite.
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        norms = torch.stack([
            torch.linalg.vector_norm(g, dtype=torch.float64) for g in grads
        ])
        norm = torch.linalg.vector_norm(norms)
        if not torch.isfinite(norm):
            raise
        scale = (1.0 / (norm + 1.0e-6)).clamp_max(1.0)
        for g in grads:
            g.copy_(g.double() * scale)
        print("Recovered finite FP64 gradient norm", float(norm), flush=True)
        return norm


def backward_and_clip(model, ids, hidden, tape, peers):
    """Retry the same minibatch in double precision if the FP32 backward pass fails."""
    loss = model.loss(ids, hidden, tape, peers)
    loss.backward()
    try:
        return loss.detach(), clip_unit_norm(model)
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
    model.zero_grad(set_to_none=True)
    print("Retrying nonfinite gradients on the same batch in FP64", flush=True)
    precise = deepcopy(model).double()
    retry = precise.loss(ids, hidden, tape, peers)
    if not torch.isfinite(retry):
        raise ArithmeticError("Nonfinite loss even in FP64")
    retry.backward()
    norm = clip_unit_norm(precise)
    for p, q in zip(model.parameters(), precise.parameters(), strict=True):
        if q.grad is not None:
            p.grad = q.grad.to(p.dtype)
    return retry.detach(), norm


@dataclass(frozen=True)
class Config:
    inputs: int
    outputs: int
    vocab: int
    native_width: int
    native_depth: int
    width: int = 64
    heads: int = 4
    depth: int = 24
    read_native: bool = True
    mirror_native: bool | None = None
    # Preserve the raw exchange used in the pilot and original permutation runs.
    normalize_exchange: bool = False

    def __post_init__(self):
        # A fresh model reads the safe prefix in both directions unless disabled.
        if self.mirror_native is None:
            object.__setattr__(self, "mirror_native", self.read_native)

    @classmethod
    def from_checkpoint(cls, config):
        # Snapshots predating this field have no backward activation projections.
        return cls(**{"mirror_native": False, **config})

    @property
    def length(self):
        return self.inputs + self.outputs


def gap(size, generator, length, device):
    # Each nonempty interval occurs once. The empty interval occurs once too.
    starts, ends = torch.triu_indices(length, length, device=device)
    choice = torch.randint(len(starts) + 1, (size,), device=device, generator=generator)
    pos = torch.arange(length, device=device)
    return (
        (choice[:, None] > 0)
        & (pos >= starts[choice - 1, None])
        & (pos <= ends[choice - 1, None])
    )


DEFAULT_MASK_MODE = "permutation"
MASK_MODES = (DEFAULT_MASK_MODE, "mixed", "scoring")


def random_subset(size, length, generator, device="cpu"):
    """Uniform hidden count in 1..L, uniform subset given the count."""
    count = torch.randint(1, length + 1, (size, 1), generator=generator, device=device)
    # Each column gets a distinct reveal rank. This also avoids float-key ties.
    ranks = torch.stack(
        [
            torch.randperm(length, generator=generator, device=device)
            for _ in range(size)
        ]
    )
    return ranks < count


def masks(cfg, size, generator, device="cpu", mode=DEFAULT_MASK_MODE):
    """Sample one hidden subset of the whole execution, or replay a pilot policy."""
    n, m = cfg.inputs, cfg.outputs
    if mode == "permutation":
        return random_subset(size, n + m, generator, device)
    if mode not in ("mixed", "scoring"):
        raise ValueError("Unknown mask sampler")
    # Keep the original pilot draws in exactly the same order for checkpoint replay.
    left = gap(size, generator, n, device)
    right = gap(size, generator, m, device)
    empty = ~(left.any(1) | right.any(1))
    while empty.any():
        left[empty] = gap(int(empty.sum()), generator, n, device)
        right[empty] = gap(int(empty.sum()), generator, m, device)
        empty = ~(left.any(1) | right.any(1))
    kind = torch.randint(4, (size,), generator=generator, device=device)
    if mode == "scoring":
        kind.zero_()
    start = torch.randint(m, (size, 1), generator=generator, device=device)
    cut = torch.randint(n, (size, 1), generator=generator, device=device)
    forward = kind == 0
    left[forward] = True
    right[forward] = torch.arange(m, device=device) >= start[forward]
    left[kind == 1] = torch.arange(n, device=device) >= cut[kind == 1]
    right[kind == 1] = torch.arange(m, device=device) > start[kind == 1]
    return torch.cat((left, right), 1)


class PackedTape(NamedTuple):
    """Native states [visible positions, layers, width] and flat batch/time slots."""

    states: torch.Tensor
    slots: torch.Tensor
    batch: int
    length: int

    def project(self, kv, queries):
        # Only the query differs between roles. Scatter the small projected
        # vectors before repeating, never the 1024-wide raw states.
        values = kv(self.states)
        dense = values.new_zeros(self.batch * self.length, values.size(-1))
        dense.index_copy_(0, self.slots, values)
        dense = dense.view(self.batch, self.length, -1)
        return (
            dense
            if queries == self.batch
            else dense.repeat(queries // self.batch, 1, 1)
        )


def native_mask(allowed):
    valid = allowed.any(-1, keepdim=True)
    return allowed | ~valid, valid


class Attention(nn.Module):
    def __init__(self, cfg, source_width):
        super().__init__()
        self.heads = cfg.heads
        self.q = nn.Linear(cfg.width, cfg.width, bias=False)
        self.kv = nn.Linear(source_width, 2 * cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)

    def forward(self, query, source, allowed=None):
        def heads(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        if isinstance(source, PackedTape):
            projected = source.project(self.kv, len(query))
        else:
            projected = self.kv(source)
        k, v = projected.chunk(2, -1)
        # A query may have no legal native keys. Avoid an all -inf softmax
        # on any backend, then discard that row including its gradients.
        valid = None
        if isinstance(allowed, tuple):
            allowed, valid = allowed
        elif allowed is not None and allowed.ndim == 4:
            allowed, valid = native_mask(allowed)
        out = F.scaled_dot_product_attention(
            heads(self.q(query)), heads(k), heads(v), attn_mask=allowed
        )
        if valid is not None:
            out = out.masked_fill(~valid, 0)
        return self.out(out.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, cfg, native=False):
        super().__init__()
        d = cfg.width
        self.self_attn = Attention(cfg, d)
        self.exchange = Attention(cfg, d)
        self.normalize_exchange = cfg.normalize_exchange
        self.native = Attention(cfg, cfg.native_width) if native else None
        self.local_norm = nn.LayerNorm(d)
        self.message_norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def local(self, h, allowed, tape=None, safe=None):
        u = self.local_norm(h)
        h = h + self.self_attn(u, u, allowed)
        if self.native is not None and tape is not None:
            h = h + self.native(u, tape, safe)
        return h

    def mix(self, h, other):
        if self.normalize_exchange:
            # The sender's residual is used for both keys and values. Bound its
            # scale per position without coupling masks or adding parameters.
            other = F.layer_norm(other, (other.size(-1),))
        x = h + self.exchange(self.message_norm(h), other)
        return x + self.ff(x)


class Stack(nn.Module):
    def __init__(self, cfg, forward_direction):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.high = nn.Embedding(math.ceil(cfg.vocab / 512), d)
        self.low = nn.Embedding(512, d)
        self.position = nn.Parameter(torch.randn(cfg.length, d) * 0.2)
        self.mask = nn.Embedding(2, d)
        self.segment = nn.Embedding(2, d)
        native = cfg.read_native and (forward_direction or cfg.mirror_native)
        self.blocks = nn.ModuleList(Block(cfg, native) for _ in range(cfg.depth))
        self.register_buffer(
            "is_output", (torch.arange(cfg.length) >= cfg.inputs).long()
        )

    def embed(self, ids):
        return self.high(ids // 512) + self.low(ids % 512)

    def initial(self, ids, hidden):
        obs = self.embed(ids.masked_fill(hidden, 0))
        return (
            torch.where(hidden[..., None], self.mask(self.is_output), obs)
            + self.position
            + self.segment(self.is_output)
        )


class Vocabulary(nn.Module):
    """Normalized word probability via high and low ID digits, with no sampled negatives."""

    def __init__(self, d, vocab):
        super().__init__()
        self.radix = min(512, vocab)
        self.groups = math.ceil(vocab / self.radix)
        self.vocab = vocab
        self.group = nn.Linear(d, self.groups)
        self.key = nn.Embedding(self.groups, d)
        self.token = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.radix))

    def logp(self, h, ids):
        group, token = ids // self.radix, ids % self.radix
        a = self.group(h).log_softmax(-1).gather(-1, group[..., None])
        b = self.token(h + self.key(group))
        if self.vocab % self.radix:
            bad = (
                group[..., None] * self.radix
                + torch.arange(self.radix, device=h.device)
                >= self.vocab
            )
            b = b.masked_fill(bad, -torch.inf)
        return (a + b.log_softmax(-1).gather(-1, token[..., None])).squeeze(-1)


class Estimator(nn.Module):
    """One fixed prompt law per fit. The law-only receiver needs no native replay."""

    def __init__(self, cfg):
        super().__init__()
        if (
            min(cfg.inputs, cfg.outputs, cfg.depth, cfg.heads, cfg.width) < 1
            or cfg.width % cfg.heads
            or cfg.depth > cfg.native_depth
        ):
            raise ValueError("Invalid estimator dimensions")
        if cfg.mirror_native and not cfg.read_native:
            raise ValueError("Mirrored native attention requires native states")
        self.cfg = cfg
        self.fwd = Stack(cfg, True)
        self.bwd = Stack(cfg, False)
        self.history = Attention(cfg, cfg.width)
        self.peer = Attention(cfg, cfg.width)
        self.law = nn.Parameter(torch.zeros(cfg.width))
        self.readout = nn.Sequential(
            nn.LayerNorm(2 * cfg.width),
            nn.Linear(2 * cfg.width, cfg.width),
            nn.LayerNorm(cfg.width),
        )
        self.head = Vocabulary(cfg.width, cfg.vocab)
        self.register_buffer(
            "causal", torch.ones(cfg.length, cfg.length, dtype=torch.bool).tril()
        )
        self.taps = [
            (i + 1) * cfg.native_depth // cfg.depth - 1 for i in range(cfg.depth)
        ]

    def law_vector(self):
        return self.law

    def forward(self, ids, hidden, tape=None, histories=None):
        f = self.fwd.initial(ids, hidden) + self.law_vector()
        b = self.bwd.initial(ids, hidden)
        if histories is not None:
            # Independent discovery inputs only. Route their pre-exchange messages
            # to peers and give the third receiver no access to either group.
            history_pos = (
                torch.arange(histories.size(1), device=f.device) % self.cfg.inputs
            )
            history_states = self.fwd.embed(histories) + self.fwd.position[history_pos]
            visible = f + self.history(f, history_states)
            peer = f + self.peer(f, visible, self.causal)
            f = torch.cat((visible, peer, f))
            b = b.repeat(3, 1, 1)
        native = None
        safe = backward_safe = None
        if tape is not None and self.cfg.read_native:
            # Mask before projection. Even a visible suffix may depend on a gap.
            packed = isinstance(tape, PackedTape)
            length = tape.length if packed else tape.size(2)
            prefix = hidden[:, :length].cumsum(1) == 0
            if packed:
                # Enforce causality again on device, including static graph padding.
                permitted = prefix.flatten().index_select(0, tape.slots)
                visible = tape.states.masked_fill(~permitted[:, None, None], 0)
                states = F.layer_norm(visible.to(f.dtype), (self.cfg.native_width,))
                layers = states.transpose(0, 1).contiguous().unbind()
                native = [tape._replace(states=layers[t]) for t in self.taps]
            else:
                visible = (
                    tape[:, self.taps].masked_fill(~prefix[:, None, :, None], 0).float()
                )
                states = F.layer_norm(visible.to(f.dtype), (self.cfg.native_width,))
                if histories is not None:
                    states = states.repeat(3, 1, 1, 1)
                native = states.unbind(1)
            if histories is not None:
                prefix = prefix.repeat(3, 1)
            permitted = prefix[:, None, None, :]
            safe = self.causal[:, :length] & permitted
            if self.cfg.mirror_native:
                # Reverse the query direction, never the prefix safety rule.
                backward_safe = self.causal.T[:, :length] & permitted
            if packed:
                # Both masks are invariant across depth.
                safe = native_mask(safe)
                if backward_safe is not None:
                    backward_safe = native_mask(backward_safe)
        for t, (a, z) in enumerate(zip(self.fwd.blocks, self.bwd.blocks, strict=True)):
            u = a.local(f, self.causal, None if native is None else native[t], safe)
            reverse = None if backward_safe is None else native[-1 - t]
            v = z.local(b, self.causal.T, reverse, backward_safe)
            f, b = a.mix(u, v), z.mix(v, u)
        return self.readout(torch.cat([f, b], -1))

    def loss(self, ids, hidden, tape, histories):
        h = self(ids, hidden, tape, histories)
        roles = 3 if histories is not None else 1
        label = ids.repeat(roles, 1)
        target = hidden.repeat(roles, 1)
        terms = -self.head.logp(h[target], label[target])
        return (terms / target.sum(1)[:, None].expand_as(target)[target]).sum() / len(h)

    def snapshot(self):
        return dict(config=asdict(self.cfg), weights=self.state_dict())

    @classmethod
    def restore(cls, snapshot, device="cpu"):
        model = cls(Config.from_checkpoint(snapshot["config"]))
        model.load_state_dict(snapshot["weights"])
        return model.to(device).eval()

    @torch.no_grad()
    def log_rates(self, queries):
        """Cumulative log probability at every queried output prefix, law-only."""
        n, m = self.cfg.inputs, self.cfg.outputs
        if queries.ndim != 2 or queries.shape[1] > m:
            raise ValueError("Queries must be a batch of output prefixes")
        if queries.shape[1] == 0:
            return queries.new_empty(queries.shape, dtype=torch.float64)
        ids = queries.new_zeros(len(queries), n + m)
        hidden = torch.ones_like(ids, dtype=torch.bool)
        lp = []
        for j, y in enumerate(queries.T):
            state = self(ids, hidden)[:, n + j]
            lp.append(self.head.logp(state, y))
            ids[:, n + j] = y
            hidden[:, n + j] = False
        return torch.stack(lp, dim=1).double().cumsum(1)
