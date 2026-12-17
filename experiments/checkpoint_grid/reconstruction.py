"""Exact plain-SGD readout, independent of the estimator and body dynamics."""

import torch
from torch.nn import functional as F


def residual(logits, targets):
    r = -logits.softmax(-1)
    return r.scatter_add_(-1, targets[..., None], torch.ones_like(r[..., :1]))


class SGDHead:
    """Factors for W_t = W_0 + sum_{s<=t} (lr_s/B) R_s^T H_s."""

    def __init__(self, initial, states, residuals, rates):
        steps, block, width = states.shape
        if (
            residuals.shape != (steps, block, len(initial))
            or initial.size(1) != width
            or rates.shape != (steps,)
        ):
            raise ValueError("Inconsistent SGD factors")
        self.initial = initial.detach()
        self.keys = (states.detach() * (rates.detach()[:, None, None] / block)).flatten(
            0, 1
        )
        self.values = residuals.detach().flatten(0, 1)
        self.times = torch.arange(1, steps + 1, device=states.device).repeat_interleave(
            block
        )

    def __call__(self, h, t):
        """h has one time index per prefix. Keys from later training steps are excluded."""
        if tuple(t.shape) != tuple(h.shape[:-1]):
            raise ValueError("Expected one checkpoint index for each hidden vector")
        score = (h @ self.keys.T).masked_fill(self.times > t[..., None], 0.0)
        return torch.addmm(
            F.linear(h, self.initial).flatten(0, -2), score.flatten(0, -2), self.values
        ).view(*t.shape, -1)

    @classmethod
    def from_byte_records(cls, c, records):
        # Byte experiment uses a zero, untied head and one mean CE step per record.
        d = (c.layers + 1) * c.width
        f = records.features[1:]
        current = f[..., 2 * d - c.width : 2 * d]
        r = residual(f[..., 2 * d : 2 * d + c.vocab], records.text[1:, 1:])
        return cls(f.new_zeros(c.vocab, c.width), current, r, f[:, 0, -1])


def compact(paths, spans):
    """Pack the visible input interval after start. Last available state anchors gaps."""
    visible = ~spans[..., 0, :]
    ids = paths[..., :-1]
    if not visible[..., 0].all() or visible.shape != ids.shape:
        raise ValueError("Missing start or inconsistent masks")
    rank = visible.long().cumsum(-1) - 1
    packed = torch.zeros_like(ids)
    index = visible.nonzero(as_tuple=True)
    packed[(*index[:-1], rank[index])] = ids[index]
    return packed, rank


def contrast_bound(logp, weight, selected, radii, chunk=4096):
    """Per-event log bounds using radius ||h_true - h_hat|| at each prefix.

    selected: [prefixes, events, positions]. The probabilities are the estimator's.
    Stream vocabulary chunks to bound memory. Accumulate log-sum-exp in float64.
    """
    if (radii < 0).any():
        raise ValueError("Negative error radius")
    result = logp.new_zeros(selected.shape[:2], dtype=torch.float64)
    for i in range(logp.shape[1]):
        # Earlier positions often share one common selected token across endings.
        ids = selected[:, :, i]
        identical = torch.equal(ids, ids[:, :1].expand_as(ids))
        chosen = weight[ids[:, :1] if identical else ids]
        acc = result.new_full(chosen.shape[:2], -torch.inf)
        for j in range(0, len(weight), chunk):
            w = weight[j : j + chunk]
            d = torch.cdist(
                chosen.flatten(0, 1).double(),
                w.double(),
                compute_mode="use_mm_for_euclid_dist",
            ).unflatten(0, chosen.shape[:2])
            same = ids[:, : chosen.size(1), None] == torch.arange(
                j, j + len(w), device=w.device
            )
            d.masked_fill_(same, 0.0)
            z = (
                logp[:, None, i, j : j + chunk].double()
                + radii[:, None, i, None].double() * d
            )
            acc = torch.logaddexp(acc, z.logsumexp(-1))
        result += acc
    return result
