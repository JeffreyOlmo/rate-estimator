"""Infer fixed hidden correspondences from CE. The layout perturbation is external to align()."""

import torch
from torch import nn
from torch.nn import functional as F

from .lab import LearnedEdges, H, N, unpack


class Aligned(LearnedEdges):
    def __init__(self, width, mode, seed):
        super().__init__(width)
        unknown = {
            "input": ["input"],
            "both": ["input", "output"],
            "all": ["input", "output", "contexts"],
        }
        axes = {"input": H, "output": H, "contexts": N}
        self.maps = nn.ParameterDict()
        # The wrapper presents the same unknown permutation at every call. No
        # permutation or identifying label is used by align().
        g = torch.Generator(device="cpu").manual_seed(seed + 1941753)
        for key in unknown[mode]:
            size = axes[key]
            self.register_buffer(
                "presentation_" + key, torch.randperm(size, generator=g)
            )
            self.maps[key] = nn.Parameter(torch.zeros(size, size))
        self.style = "learned"

    def weights(self, name):
        values = self.maps[name]
        if self.style == "hard":
            return F.one_hot(values.argmax(1), len(values)).to(values)
        if self.style == "uniform":
            return torch.full_like(values, 1 / len(values))
        if self.style != "learned":
            raise ValueError(self.style)
        return (8 * values).softmax(1)

    def present(self, p):
        e, u, c, w, b = unpack(p)
        if "contexts" in self.maps:
            e = e.index_select(1, self.presentation_contexts)
        if "input" in self.maps:
            e = e.index_select(2, self.presentation_input)
        if "output" in self.maps:
            w = w.index_select(2, self.presentation_output)
        return e, u, c, w, b

    def align(self, presented, context=None):
        e, u, c, w, b = presented
        if "contexts" in self.maps:
            rows = self.weights("contexts")
            if context is None:
                e = rows @ e
            else:
                e = torch.bmm(rows.index_select(0, context)[:, None, :], e)
        elif context is not None:
            e = e.gather(1, context[:, None, None].expand(-1, 1, H))
        e = e @ self.weights("input").T
        if "output" in self.maps:
            w = w @ self.weights("output").T
        return e, u, c, w, b

    def forward(self, p, context=None):
        displayed = self.present(p)
        return self.apply_layers(*self.align(displayed, context))

    @torch.no_grad()
    def audit(self):
        assert self.style == "learned"
        result = {}
        for key in self.maps:
            target = getattr(self, "presentation_" + key).argsort()
            learned = self.weights(key)
            scores = learned.gather(1, target[:, None])
            result[key] = dict(
                size=len(target),
                recovered=int((learned.argmax(1) == target).sum()),
                mean=float(scores.mean()),
                minimum=float(scores.min()),
                mass=scores.flatten().tolist(),
                chosen=learned.argmax(1).tolist(),
                truth=target.tolist(),
            )
        return result
