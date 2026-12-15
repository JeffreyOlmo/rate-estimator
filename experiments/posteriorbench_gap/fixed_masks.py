"""Exact per-record budgets for the shared PosteriorBench estimator."""

import hashlib
import random

import torch

from .model import random_subset


def make_plan(bank, seed, repetitions=64):
    """Draw a new independent uniform-count mask on every visit, with replacement."""
    if repetitions < 1:
        raise ValueError("Need a positive mask budget")
    train = bank["splits"]["train"][:, 1]
    if not len(train) or len(train.unique()) != len(train):
        raise ValueError("Expected one independent index per training record")
    length = bank["tokens"].size(1)
    order_rng = torch.Generator().manual_seed(seed + 3)
    mask_rng = torch.Generator().manual_seed(seed + 2)
    index = torch.cat([
        train[torch.randperm(len(train), generator=order_rng)] for _ in range(repetitions)
    ])
    hidden = torch.empty((len(index), length), dtype=torch.bool)
    limits = torch.zeros(len(bank["tokens"]), dtype=torch.long)
    for rows, masks in zip(index.split(4096), hidden.split(4096), strict=True):
        masks.copy_(random_subset(len(rows), length, mask_rng))
        limits.scatter_reduce_(0, rows, masks.long().argmax(1), reduce="amax")
    visits = torch.bincount(index, minlength=len(limits))
    if (visits[train] != repetitions).any() or visits.sum() != len(train) * repetitions:
        raise RuntimeError("Unequal visit counts or non-training rows")
    if not hidden.any(dim=1).all():
        raise RuntimeError("Empty mask")
    digest = hashlib.sha256(index.numpy().tobytes())
    digest.update(hidden.numpy().tobytes())
    return dict(index=index, hidden=hidden, limits=limits, cursor=0,
                audit=dict(records=len(train), examples=len(index), targets=int(hidden.sum()),
                           min_masks=int(visits[train].min()), max_masks=int(visits[train].max()),
                           plan_sha256=digest.hexdigest()))


def interleave(plans, batch_size, seed):
    """Shuffle prompt blocks, keeping the same per-prompt order as the replay plan."""
    counts = [len(p["index"]) for p in plans]
    if batch_size < 1 or any(n % batch_size for n in counts):
        raise ValueError("Each prompt must fill whole batches without padding or dropping")
    remaining = [n // batch_size for n in counts]
    rng = random.Random(seed)
    order = []
    while any(remaining):
        active = [i for i, n in enumerate(remaining) if n]
        rng.shuffle(active)
        order.extend(active)
        for i in active:
            remaining[i] -= 1
    return order


def next_batch(plan, batch_size):
    start = plan["cursor"]
    stop = start + batch_size
    if stop > len(plan["index"]):
        raise RuntimeError("Mask budget exceeded")
    plan["cursor"] = stop
    return plan["index"][start:stop], plan["hidden"][start:stop]
