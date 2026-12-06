"""Draw complete groups together so histories can attend to their peers."""

import torch


def candidate_groups(n, size, rng, device, scores=None):
    """Uniform candidate draws give every window equal inclusion probability."""
    if not 2 <= size <= n:
        raise ValueError("Require at least two distinct windows per group")
    order = torch.randperm(n, generator=rng, device=device)
    if scores is not None:
        if scores.shape != (n,) or not torch.isfinite(scores).all():
            raise ValueError("Invalid source projection")
        order = order[scores[order].argsort(stable=True)]
        parts = []
        for bucket in order.tensor_split(size):
            parts.append(
                bucket[torch.randperm(len(bucket), generator=rng, device=device)]
            )
        order = torch.cat(parts)
    if n % size == 0:
        return order.reshape(size, -1).T.contiguous()
    # Balanced cyclic groups also work when no equal-size partition exists.
    # Every window participates in exactly 'size' of the candidate groups.
    anchors = torch.arange(n, device=device)[:, None]
    offset = torch.arange(size, device=device) * n // size
    return order[(anchors + offset) % n]


def priority_proposal(error, uniform_share=0.1):
    if not 0 < uniform_share <= 1 or error.ndim != 1 or not error.numel():
        raise ValueError("Expected a nonempty corpus and positive uniform share")
    if not torch.isfinite(error).all() or (error < 0).any():
        raise ValueError("Invalid corpus priority")
    uniform = torch.full_like(error, 1 / len(error), dtype=torch.float64)
    total = error.double().sum()
    if total == 0:
        return uniform
    return uniform_share * uniform + (1 - uniform_share) * error.double() / total
