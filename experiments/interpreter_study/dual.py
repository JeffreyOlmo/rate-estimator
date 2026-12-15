"""The two-stack estimator with right-aligned positions for variable-length laws.

A minibatch has one original prompt length. No positions are padded or truncated.
The only evidence in isolated rate scoring is the law and revealed output tokens.
"""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.posteriorbench_gap.model import Config as Config, Estimator, Vocabulary


def full_logp(head, h):
    """Expand the same hierarchical log likelihood as Vocabulary.logp."""
    if hasattr(head, "all_logp"):
        return head.all_logp(h)
    first = head.group(h).float().log_softmax(-1)
    second = head.token(h.unsqueeze(-2) + head.key.weight).float()
    if head.vocab % head.radix:
        ix = torch.arange(head.groups * head.radix, device=h.device).view(
            head.groups, head.radix
        )
        second = second.masked_fill(ix >= head.vocab, -torch.inf)
    return (first[..., None] + second.log_softmax(-1)).flatten(-2)[..., : head.vocab]


class MarkerHead(nn.Module):
    """One independent Bernoulli marker row, with the native law on its complement."""

    def __init__(self, d, vocab):
        super().__init__()
        self.vocab = vocab
        self.native = Vocabulary(d, vocab - 1)
        self.marker = nn.Linear(d, 1)

    def logp(self, h, ids):
        gate = self.marker(h).squeeze(-1).float()
        native = self.native.logp(h, ids.clamp_max(self.vocab - 2))
        return torch.where(
            ids == self.vocab - 1, F.logsigmoid(gate), native + F.logsigmoid(-gate)
        )

    def all_logp(self, h):
        gate = self.marker(h).float()
        return torch.cat(
            (full_logp(self.native, h) + F.logsigmoid(-gate), F.logsigmoid(gate)), -1
        )


class DenseHead(nn.Module):
    """Full CE, either a free output matrix or a frozen subject vocabulary basis."""

    def __init__(self, d, vocab, basis=None):
        super().__init__()
        self.vocab = vocab
        self.register_buffer("basis", basis, persistent=False)
        self.project = nn.Linear(d, vocab if basis is None else basis.shape[0])
        if basis is not None:
            self.bias = nn.Parameter(torch.zeros(vocab))

    def all_logp(self, h):
        z = self.project(h)
        if self.basis is not None:
            z = z @ self.basis + self.bias
        return z.float().log_softmax(-1)

    def logp(self, h, ids):
        return self.all_logp(h).gather(-1, ids[..., None]).squeeze(-1)


class MultiLaw(Estimator):
    def __init__(self, cfg, laws=8):
        super().__init__(cfg)
        self.offset = nn.Parameter(torch.randn(laws, cfg.width) * 0.25)

    def forward(self, ids, hidden, law, tape=None, histories=None, extra=None):
        n = ids.size(1) - self.cfg.outputs
        if not 1 <= n <= self.cfg.inputs:
            raise ValueError("Bad prompt length")
        start = self.cfg.inputs - n

        def initial(stack):
            segment = stack.is_output[start:]
            obs = stack.embed(ids.masked_fill(hidden, 0))
            return (
                torch.where(hidden[..., None], stack.mask(segment), obs)
                + stack.position[start:]
                + stack.segment(segment)
            )

        f = initial(self.fwd) + self.law + self.offset.index_select(0, law)[:, None]
        b = initial(self.bwd)
        if extra is not None:
            f, b = self.condition(f, b, extra)
        causal = self.causal[start:, start:]
        if histories is not None:
            if histories.shape[1] != 2 * n:
                raise ValueError("Two independent discovery prompts")
            mem = self.fwd.embed(histories) + self.fwd.position[
                start : self.cfg.inputs
            ].repeat(2, 1)
            visible = f + self.history(f, mem)
            peer = f + self.peer(f, visible, causal)
            f = torch.cat((visible, peer, f))
            b = b.repeat(3, 1, 1)
        layers = forward_ok = backward_ok = None
        if tape is not None and self.cfg.read_native:
            length = tape.shape[2]
            prefix = hidden[:, :length].cumsum(1) == 0
            clean = torch.stack([tape[:, t] for t in self.taps], 1).masked_fill(
                ~prefix[:, None, :, None], 0
            )
            clean = F.layer_norm(clean.float(), (self.cfg.native_width,))
            if histories is not None:
                clean = clean.repeat(3, 1, 1, 1)
                prefix = prefix.repeat(3, 1)
            layers = clean.unbind(1)
            forward_ok = causal[:, :length] & prefix[:, None, None, :]
            backward_ok = causal.T[:, :length] & prefix[:, None, None, :]
        for t, (a, z) in enumerate(zip(self.fwd.blocks, self.bwd.blocks)):
            u = a.local(f, causal, None if layers is None else layers[t], forward_ok)
            v = z.local(
                b, causal.T, None if layers is None else layers[-1 - t], backward_ok
            )
            if extra is not None:
                u, v = self.read_memory(t, u, v, extra, histories is not None)
            f, b = a.mix(u, v), z.mix(v, u)
        return self.readout(torch.cat([f, b], -1))

    def loss_by_role(
        self,
        ids,
        hidden,
        law,
        tape,
        histories,
        score,
        targets,
        cut=None,
        teacher=None,
        extra=None,
    ):
        h = self(ids, hidden, law, tape, histories, extra)
        roles = 3 if histories is not None else 1
        if cut is not None:
            idx = cut.repeat(roles)
            h = h[torch.arange(len(h), device=h.device), idx]
            if teacher is not None:
                logq = full_logp(self.head, h)
                losses = -(logq.view(roles, len(ids), -1) * teacher[None]).sum(-1)
                return losses.mean(1)
            t = targets.gather(1, cut[:, None]).squeeze(-1)
            return -self.head.logp(h, t.repeat(roles)).view(roles, len(ids)).mean(1)
        terms = -self.head.logp(h, targets.repeat(roles, 1)).view(roles, len(ids), -1)
        return ((terms * score[None]).sum(-1) / score.sum(1)[None]).mean(1)

    @torch.no_grad()
    def score_factors(self, ids, law):
        n = ids.size(1) - self.cfg.outputs
        out = []
        for j in range(self.cfg.outputs):
            pos = torch.arange(ids.size(1), device=ids.device)
            mask = ((pos < n) | (pos >= n + j))[None].expand_as(ids)
            z = self(ids, mask, law)[:, n + j]
            out.append(self.head.logp(z, ids[:, n + j]))
        return torch.stack(out, 1).double()


def mask_plan(mode, batch, n, m, gen, device):
    """Return visibility and loss masks separately. No target is revealed."""
    length = n + m
    pos = torch.arange(length, device=device)[None]

    def draw(k):
        return torch.randint(k, (batch, 1), generator=gen, device=device)

    def unif(shape):
        return torch.rand(shape, device=device, dtype=torch.float64, generator=gen)

    count = draw(length) + 1
    ranks = unif((batch, length)).argsort(1)
    random = ranks < count
    start = draw(m)
    next_token = pos == n + start
    scoring = (pos < n) | (pos >= n + start)
    # The four mask-only comparisons consume the same random draws so all
    # visited trajectories and the cut in the forward component are paired.
    if mode != "one":
        cut = draw(length * (length + 1) // 2 if mode == "gap" else n)
        group = draw(10)
    if mode == "random":
        return random, random, None
    if mode == "scoring":
        return scoring, next_token, None
    if mode == "gap":
        # A uniformly sampled nonempty interval among all contiguous intervals.
        v = cut
        hi = ((8 * v + 1).double().sqrt().sub(1) / 2).long()
        lo = v - hi * (hi + 1) // 2
        mask = (pos >= lo) & (pos <= hi)
        return mask, mask, None
    if mode == "one":
        # Half are law-only, half see the entire input. Only the next target
        # is ever scored, including on non-native contexts.
        known = draw(2).bool()
        hidden = scoring & (~known | (pos >= n))
        return hidden, next_token, n + start[:, 0]
    weights = {"mixed": (1, 1), "balanced": (2, 5), "inverse": (7, 1), "equal": (5, 5)}
    if mode in weights:
        ib, fw = weights[mode]
        posterior = ((pos >= cut) & (pos < n)) | (pos >= (n + start + 1))
        inverse = group < ib
        forward = group >= 10 - fw
        hidden = torch.where(inverse, posterior, torch.where(forward, scoring, random))
        loss = torch.where(
            inverse, pos == cut, torch.where(forward, next_token, random)
        )
        return hidden, loss, None
    raise ValueError(mode)


def fingerprint(ids, dim, dtype=torch.float32, depth=4):
    """Deterministic per-prefix pseudo-random features. Never read a later ID."""
    t = torch.arange(ids.size(1), device=ids.device, dtype=torch.int64) + 1
    p = (ids.long() + 1) * (t * 73856093 + 19349663)
    key = (p ^ (p >> 13)).cumsum(1)
    f = torch.arange(dim * depth, device=ids.device, dtype=torch.int64)
    v = (key[:, :, None] ^ (f * 2654435761)) & 0xFFFFFFFF
    v = ((v ^ (v >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    v = ((v ^ (v >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    v = (v ^ (v >> 16)).float() * (2 / 4294967296.0) - 1
    return v.view(len(ids), ids.size(1), depth, dim).transpose(1, 2).to(dtype)
