"""A completely enumerable neural language-model family and counterfactuals."""

import math
import torch
from torch import nn
from torch.nn import functional as F

K = 4
H = 8
N = K * K
ROWS = N + H + K
TRAIN = 64
DEV = 16
SAME = 16
NOVEL = 32
S = TRAIN + DEV + SAME + NOVEL
END = 2048
SNAPS = (
    0,
    1,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    4608,
    5120,
    6144,
)
PROBES = (0, 6, 9, 15)


def random_parameters(s, g, device):
    # All 236 entries in this vector have semantic roles.
    def noise(*shape):
        return torch.randn(s, *shape, device=device, generator=g)

    return torch.cat(
        [
            0.68 * noise(N * H),
            noise(H * H) / math.sqrt(H),
            0.07 * noise(H),
            noise(K * H) / math.sqrt(H),
            0.07 * noise(K),
        ],
        1,
    )


def kernels(s, g, device):
    def noise(*shape):
        return torch.randn(s, *shape, device=device, generator=g)

    logits = 1.45 * noise(N, K) + 1.1 * noise(K, K).repeat(1, K, 1) + 0.80 * noise(1, K)
    return logits.softmax(-1)


def sources(g, device):
    base = kernels(S, g, device)
    # Independent initializations on 16 of the first 64 training rules.
    base[TRAIN + DEV : TRAIN + DEV + SAME] = base[:SAME].clone()
    # Independent source for the post-freeze distribution shift.
    shift = kernels(S, g, device)
    shift[TRAIN + DEV : TRAIN + DEV + SAME] = shift[:SAME].clone()
    return base, shift


def unpack(p):
    e, u, c, w, b = p.split((N * H, H * H, H, K * H, K), -1)
    return (
        e.unflatten(-1, (N, H)),
        u.unflatten(-1, (H, H)),
        c,
        w.unflatten(-1, (K, H)),
        b,
    )


def network(p, fn1=F.gelu, fn2=F.gelu):
    """Embedding and hidden-unit matrix rows are indexed by output unit."""
    e, u, c, w, b = unpack(p)
    a = fn1(e)
    z = fn2(torch.bmm(a, u.transpose(1, 2)) + c[:, None])
    logits = torch.bmm(z, w.transpose(1, 2)) + b[:, None]
    return logits, torch.stack((a, z), 2)


def truth(transition, law, m=4):
    """Exact marginal by a forward recursion on the last two symbols. Lexicographic."""
    assert transition.shape[1:] == (N, K)
    state = (law[:, :, None] * transition).view(-1, K, K, K).sum(1)  # b,y0
    if m == 1:
        return state.sum(1)
    prob = (state[..., None] * transition.view(-1, K, K, K)).sum(1).flatten(1)
    for _ in range(2, m):
        nxt = transition.repeat(1, prob.size(1) // N, 1)
        prob = (prob[..., None] * nxt).flatten(1)
    return prob


def strings(m, device):
    vals = torch.arange(K**m, device=device)[:, None]
    return vals // (K ** torch.arange(m - 1, -1, -1, device=device)) % K


def law_panel(s, device, kind="uniform", g=None):
    if kind == "uniform":
        return torch.full((s, N), 1 / N, device=device)
    if kind == "shift":
        # A nonproduct, low-entropy family outside the range of training.
        i = torch.arange(s, device=device)[:, None]
        loc = torch.arange(N, device=device)[None]
        return 0.96 * (loc == ((i * 7 + 2) % N)).float() + 0.04 / N
    if kind == "train":
        z = torch.randn(s, N, device=device, generator=g)
        return z.softmax(-1)
    raise ValueError(kind)


def sample_cat(p, uniform):
    return (uniform > p.cumsum(-1)[..., :-1]).sum(-1)


def walk(prob, x, m, u):
    """Each row has a separate teacher. x is a pair ID. u contains m independent uniforms."""
    ar = torch.arange(len(prob), device=prob.device)
    seq = [x // K, x % K]
    soft = []
    for j in range(m):
        cur = seq[-2] * K + seq[-1]
        p = prob[ar, cur]
        soft.append(p)
        seq.append(sample_cat(p, u[:, j, None]))
    return torch.stack(seq, 1), torch.stack(soft, 1)


def native(states, ids):
    # Position zero has no previous symbol. The first pair ends at position one.
    ix = ids[:, :-2] * K + ids[:, 1:-1]
    h = states.gather(1, ix[..., None, None].expand(-1, -1, 2, H)).transpose(1, 2)
    return F.pad(h, (0, 0, 1, 0))


def raw_rows(p):
    """All embedding, intermediate and output rows, including all biases."""
    e, u, c, w, b = unpack(p)
    return torch.cat(
        [
            F.pad(e, (0, 1)),
            torch.cat([u, c[..., None]], -1),
            torch.cat([w, b[..., None]], -1),
        ],
        1,
    )


def intervention(p, kind):
    """Deterministic edits, paired within the same teacher and query."""
    q = p.clone()
    e, _, _, w, b = unpack(q)
    which = torch.arange(len(p), device=p.device)
    if kind in ("up", "down", "large"):
        b[which, which % K] += dict(up=2.0, down=-2.0, large=5.0)[kind]
    elif kind == "readout":
        i, j = which % K, (which + 1) % K
        for t in (w, b):
            t[which, i], t[which, j] = t[which, j].clone(), t[which, i].clone()
    elif kind == "row":
        e[:, 0] = e[:, N - 1].clone()
    elif kind == "dormant":
        e[:, N - 1] = e[:, 0].clone()
    elif kind == "none":
        pass
    else:
        raise ValueError(kind)
    return q


def permute_hidden(p, gen):
    """Randomly rename both hidden layers independently, preserving the function."""
    e, u, c, w, b = unpack(p)

    def order():
        return torch.rand(len(p), H, device=p.device, generator=gen).argsort(1)

    i, j = order(), order()
    e = e.gather(2, i[:, None].expand(-1, N, -1))
    u = u.gather(2, i[:, None].expand(-1, H, -1)).gather(
        1, j[:, :, None].expand(-1, -1, H)
    )
    c = c.gather(1, j)
    w = w.gather(2, j[:, None].expand(-1, K, -1))
    return torch.cat([e.flatten(1), u.flatten(1), c, w.flatten(1), b], 1)


def select_context(p, context=None):
    e, u, c, w, b = unpack(p)
    if context is not None:
        e = e.gather(1, context[:, None, None].expand(-1, 1, H))
    return e, u, c, w, b


def dkl(p, q):
    # Both arguments normalized. No approximate clipping of probabilities near zero.
    a, b = p.double(), q.double()
    return (torch.special.xlogy(a, a) - torch.special.xlogy(a, b)).sum(-1)


class Wired(nn.Module):
    """Hardcoded graph with unknown scalar nonlinearities shared across neurons."""

    def __init__(self, width=32):
        super().__init__()

        def act():
            return nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, 1))

        self.f = act()
        self.g = act()

    def forward(self, p, context=None):
        return self.apply_layers(*select_context(p, context))

    def apply_layers(self, e, u, c, w, b):
        def scalar(fn):
            return lambda x: fn(x[..., None]).squeeze(-1)

        a = scalar(self.f)(e)
        z = scalar(self.g)(torch.bmm(a, u.transpose(1, 2)) + c[:, None])
        return torch.bmm(z, w.transpose(1, 2)) + b[:, None]


class LearnedEdges(nn.Module):
    """Shared trainable operations on a supplied graph. No subject arithmetic in the forward pass."""

    def __init__(self, width=32):
        super().__init__()

        def op(inputs, outputs):
            return nn.Sequential(
                nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs)
            )

        self.first = op(2, 8)
        self.hidden = op(9, 8)
        self.second = op(9, 8)
        self.out = op(9, 1)

    def forward(self, p, context=None):
        return self.apply_layers(*select_context(p, context))

    def apply_layers(self, e, u, c, w, b):
        r = e.size(1)
        units = u.size(1)
        edge = torch.stack(
            (
                e[:, :, None, :].expand(-1, -1, units, -1),
                u[:, None].expand(-1, r, -1, -1),
            ),
            -1,
        )
        msg = self.first(edge).sum(-2)
        mid = self.hidden(
            torch.cat((msg, c[:, None, :, None].expand(-1, r, -1, -1)), -1)
        )
        edge = torch.cat(
            (
                mid[:, :, None, :, :].expand(-1, -1, K, -1, -1),
                w[:, None, :, :, None].expand(-1, r, -1, -1, -1),
            ),
            -1,
        )
        msg = self.second(edge).sum(-2)
        return self.out(
            torch.cat((msg, b[:, None, :, None].expand(-1, r, -1, -1)), -1)
        ).squeeze(-1)


class Rotated(LearnedEdges):
    """Same parameters and information, incorrect pairing before aggregation."""

    def apply_layers(self, e, u, c, w, b):
        return super().apply_layers(e.roll(1, -1), u, c, w, b)


class Flat(nn.Module):
    """Concatenate the selected embedding row and the remaining parameter arrays."""

    def __init__(self, width=14):
        super().__init__()
        fields = H + H * H + H + K * H + K
        self.mlp = nn.Sequential(
            nn.Linear(fields, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, K),
        )

    def forward(self, p, context=None):
        e, u, c, w, b = select_context(p, context)
        info = torch.cat([u.flatten(1), c, w.flatten(1), b], -1)
        return self.mlp(torch.cat((e, info[:, None].expand(-1, e.size(1), -1)), 2))
