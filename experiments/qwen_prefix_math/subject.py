"""Pinned, pretrained Qwen with a trainable final-state LoRA residual.

The recurrent and attention states preceding the adapter are frozen. For a
fixed token history, replaying just the readout on saved states is exact.
Generating a new history still uses Qwen autoregressively at every draw.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from experiments.rare_arc.qwen import native


@dataclass
class Batch:
    ids: torch.Tensor
    reasoning: torch.Tensor
    actions: torch.Tensor | None
    answer_logits: torch.Tensor | None
    hidden: torch.Tensor
    cue: torch.Tensor
    choices: torch.Tensor | None
    invalid: int = 0


class Adapter(nn.Module):
    """Identity at initialization, trainable in both factors thereafter."""

    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h):
        with torch.autocast(h.device.type, enabled=False):
            x = h.float()
            return x + self.up(self.down(x))


class Subject(nn.Module):
    def __init__(self, lm, rank=16):
        super().__init__()
        self.lm = lm.eval().requires_grad_(False)
        self.adapter = Adapter(self.table.shape[1], rank).to(self.table.device)

    @classmethod
    def load(cls, directory=native.SOURCE, device="cuda", rank=16):
        lm = native.subject(directory=directory, device=device)
        if torch.device(device).type == "cuda":
            lm.bfloat16()
        return cls(lm, rank=rank).eval()

    @property
    def table(self):
        return self.lm.embed_tokens.weight

    def _screen(self, ids):
        if ids.dtype != torch.long or ids.ndim != 2 or not ids.numel():
            raise ValueError("Expected a nonempty matrix of native token IDs")
        valid = native.safe(ids) & ((ids >= 0) & (ids < len(self.table))).all(-1)
        if not valid.all():
            raise ValueError(f"Rejected {int((~valid).sum())} invalid native paths")

    @torch.no_grad()
    def base(self, ids):
        self._screen(ids)
        return self.lm(input_ids=ids, use_cache=False).last_hidden_state

    def adapt(self, h):
        return self.adapter(h)

    def logits(self, h, choices=None):
        """Apply the live adapter once, then the original tied projection."""
        w = self.table if choices is None else self.table.index_select(0, choices)
        return F.linear(self.adapt(h).to(w.dtype), w).float()

    @staticmethod
    def _draw(logits, rng):
        # Exponential race at temperature 1. Avoid multinomial's per-step
        # host synchronization for full-vocabulary autoregressive draws.
        noise = torch.empty_like(logits).exponential_(generator=rng)
        return (logits - noise.log_()).argmax(-1)

    @torch.no_grad()
    def generate(self, prefix, steps, rng, cue=None, choices=None, repeats=1):
        """Draw an unrestricted fixed-length continuation and optional action.

        Rows are ordered by prompt then by repeat. EOS is an ordinary token
        inside the fixed horizon. A supplied cue conditions the final action
        and is never counted as a draw. Actions are indices into choices.
        """
        self._screen(prefix)
        if repeats < 1 or steps < 0 or (not steps and choices is None):
            raise ValueError("Invalid continuation length or repetition count")
        cue = torch.as_tensor(
            [] if cue is None else cue, device=prefix.device, dtype=torch.long
        )
        if cue.ndim != 1 or (cue.numel() and choices is None):
            raise ValueError("Provide a shared 1D cue only with action choices")
        if cue.numel():
            self._screen(cue[None])
        if choices is not None:
            choices = torch.as_tensor(choices, device=prefix.device, dtype=torch.long)
            if choices.ndim != 1 or len(choices) < 2:
                raise ValueError("Expected a vector of possible final actions")
            self._screen(choices[:, None])
        state = self.lm(input_ids=prefix, use_cache=True)
        h = state.last_hidden_state[:, -1].clone()
        cache = state.past_key_values
        del state
        if repeats > 1:
            rows = torch.arange(len(prefix), device=prefix.device).repeat_interleave(
                repeats
            )
            cache.reorder_cache(rows)
            h = h.index_select(0, rows)
            prefix = prefix.index_select(0, rows)
        tokens, hidden = [], []
        for i in range(steps):
            hidden.append(h)
            token = self._draw(self.logits(h), rng)
            tokens.append(token)
            if i + 1 < steps:
                state = self.lm(
                    input_ids=token[:, None], past_key_values=cache, use_cache=True
                )
                h, cache = state.last_hidden_state[:, -1], state.past_key_values
        reasoning = torch.stack(tokens, dim=1) if tokens else prefix[:, :0]
        fields = [prefix, reasoning]
        actions = answer_logits = None
        if choices is not None:
            prompt = cue[None].expand(len(prefix), -1)
            tail = torch.cat((reasoning[:, -1:], prompt), dim=1)
            if tail.shape[1]:
                state = self.lm(input_ids=tail, past_key_values=cache, use_cache=True)
                h = state.last_hidden_state[:, -1]
            hidden.append(h)
            answer_logits = self.logits(h, choices)
            actions = self._draw(answer_logits, rng)
            fields.extend((prompt, choices[actions, None]))
        ids = torch.cat(fields, dim=1)
        # Includes prefix→reasoning, reasoning→cue and cue→answer boundaries.
        # No trace or sampled target is returned until this passes.
        self._screen(ids)
        return Batch(
            ids, reasoning, actions, answer_logits, torch.stack(hidden, 1), cue, choices
        )

    def _score(self, h, y):
        return -F.cross_entropy(self.logits(h), y, reduction="none")

    def replay(self, batch, chunk=128):
        """Return [batch, draws] log probabilities without a new tower pass.

        Long rollouts checkpoint each vocabulary projection to bound the
        backward memory cost. The backward then includes one more projection.
        """
        self._screen(batch.ids)
        if chunk <= 0:
            raise ValueError("Use a positive vocabulary chunk size")
        n, steps = batch.reasoning.shape
        terms = []
        if steps:
            h = batch.hidden[:, :steps].flatten(0, 1)
            y = batch.reasoning.flatten()
            if n * steps <= chunk or not torch.is_grad_enabled():
                pieces = [
                    self._score(a, b) for a, b in zip(h.split(chunk), y.split(chunk))
                ]
            else:
                pieces = [
                    checkpoint(
                        self._score, a, b, use_reentrant=False, preserve_rng_state=False
                    )
                    for a, b in zip(h.split(chunk), y.split(chunk))
                ]
            terms.append(torch.cat(pieces).view(n, steps))
        if batch.choices is not None:
            logits = self.logits(batch.hidden[:, -1], batch.choices)
            terms.append(
                -F.cross_entropy(logits, batch.actions, reduction="none")[:, None]
            )
        return torch.cat(terms, dim=1)
