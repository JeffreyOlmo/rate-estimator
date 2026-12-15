"""Variable-length, one-block version of the bidirectional gap estimator."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.posteriorbench_gap.model import Config, Estimator, random_subset


class Interpreter(Estimator):
    """At every cut the last slot is a winner, all earlier slots form its context.

    A generated token becomes an ordinary input of the next call. Thus even a
    one-step-only training run can score any continuation without extra heads.
    """

    def __init__(self, vocab, native_width, max_context, laws):
        # One extra ID reserves the never-trained marker outcome.
        super().__init__(Config(max_context, 1, vocab + 1, native_width, 1, depth=1, width=64))
        self.laws = nn.Embedding(laws, 64)
        # A fixed basis avoids untrained position parameters beyond prompt end.
        phase = torch.arange(max_context + 1)[:, None] * torch.exp(
            -math.log(10000.) * torch.arange(0, 64, 2)[None, :] / 64
        )
        for stack in (self.fwd, self.bwd):
            stack.position.requires_grad_(False)
            stack.position.copy_(torch.stack((phase.sin(), phase.cos()), -1).flatten(1))

    def forward(self, ids, hidden, law, tape=None, histories=None):
        length = ids.size(1)
        kind = self.fwd.is_output[:length].clone()
        kind[-1] = 1
        cause = self.causal[:length, :length]

        def init(stack):
            tokens = stack.embed(ids.masked_fill(hidden, 0))
            return (torch.where(hidden[..., None], stack.mask(kind), tokens)
                    + stack.position[:length] + stack.segment(kind))

        f = init(self.fwd) + self.law + self.laws.weight[law]
        b = init(self.bwd)
        if histories is not None:
            # Two independent discovery prompts. They contain no winner labels.
            h = self.fwd.embed(histories) + self.fwd.position[:histories.size(-1)]
            visible = f + self.history(f, h.flatten(1, 2))
            peer = f + self.peer(f, visible, cause)
            f = torch.cat((visible, peer, f))
            b = b.repeat(3, 1, 1)

        native = safe = reverse = None
        if tape is not None:
            t = tape.size(1)
            prefix = hidden[:, :t].cumsum(1) == 0
            native = F.layer_norm(tape.masked_fill(~prefix[..., None], 0).float(),
                                  (self.cfg.native_width,))
            if histories is not None:
                native, prefix = native.repeat(3, 1, 1), prefix.repeat(3, 1)
            safe = cause[:, :t] & prefix[:, None, None, :]
            reverse = cause.T[:, :t] & prefix[:, None, None, :]
        a, z = self.fwd.blocks[0], self.bwd.blocks[0]
        u = a.local(f, cause, native, safe)
        v = z.local(b, cause.T, native, reverse)
        return self.readout(torch.cat((a.mix(u, v), z.mix(v, u)), -1))

    def objective(self, ids, law, tape, histories, generator):
        # Uniform occurrence sampling implements count-weighted conditional CE.
        # One random mask is shared across all three receiver roles.
        hidden = random_subset(len(ids), ids.size(1), generator).to(ids.device)
        h = self(ids, hidden, law, tape, histories)
        target = hidden.repeat(3, 1)
        rows, cols = target.nonzero(as_tuple=True)
        ce = -self.head.logp(h[rows, cols], ids[rows % len(ids), cols])
        return (ce / target.sum(1)[rows]).sum() / len(h)

    @torch.no_grad()
    def score(self, law, n, outputs, batch=512):
        """Score the queried path under the law, with no subject or peer input."""
        terms = []
        for j in range(outputs.size(1)):
            visible, inverse = torch.unique(outputs[:, :j], dim=0, return_inverse=True) if j else (
                outputs[:1, :0], torch.zeros(len(outputs), dtype=torch.long, device=outputs.device)
            )
            states = []
            for prefix in visible.split(batch):
                ids = outputs.new_zeros(len(prefix), n + j + 1)
                mask = torch.ones_like(ids, dtype=torch.bool)
                ids[:, n:-1] = prefix
                mask[:, n:-1] = False
                states.append(self(ids, mask, law)[:, -1])
            terms.append(self.head.logp(torch.cat(states)[inverse], outputs[:, j]).double())
        return torch.stack(terms, 1).cumsum(1)
