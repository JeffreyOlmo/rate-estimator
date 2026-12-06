"""Exact conditional winner frequencies across a fixed training split."""

from functools import lru_cache

import numpy as np
import torch


class GlobalPrefixRates:
    def __init__(self, tokens, winners):
        if tokens.shape != winners.shape or tokens.ndim != 2 or len(tokens) == 0:
            raise ValueError(
                "Expected a winner at each position of every training window"
            )
        tokens = np.ascontiguousarray(tokens, dtype=np.int32)
        # Fixed-width lexical keys make every exact prefix a contiguous interval.
        # Byte order only affects the order of siblings, never interval membership.
        keys = tokens.view(
            np.dtype((np.void, tokens.shape[1] * tokens.itemsize))
        ).ravel()
        order = np.argsort(keys, kind="stable")
        self.rank = np.argsort(order)
        self.winners = np.asarray(winners, dtype=np.int32)[order]
        self.length = tokens.shape[1]
        self.common = np.zeros(len(tokens) + 1, dtype=np.int32)
        for start in range(1, len(tokens), 2048):
            end = min(start + 2048, len(tokens))
            mismatch = tokens[order[start:end]] != tokens[order[start - 1 : end - 1]]
            self.common[start:end] = np.where(
                mismatch.any(1), mismatch.argmax(1), self.length
            )
        self.bounds = lru_cache(maxsize=32)(self._bounds)
        self.histogram = lru_cache(maxsize=4096)(self._histogram)

    def _bounds(self, depth):
        return np.flatnonzero(self.common < depth)

    def _histogram(self, depth, lo, hi):
        ids, counts = np.unique(self.winners[lo:hi, depth], return_counts=True)
        return ids, (counts / (hi - lo)).astype(np.float32)

    def targets(self, members):
        """Sparse [flat history × cut row, winner, probability]; one row per adjacent-token cut."""
        ranks = self.rank[np.asarray(members).reshape(-1)]
        cuts = self.length - 1
        singles = np.ones((len(ranks), cuts), dtype=bool)
        rows, labels, weights = [], [], []
        for i, rank in enumerate(ranks):
            shared = min(cuts, max(self.common[rank], self.common[rank + 1]))
            for depth in range(1, shared + 1):
                boundaries = self.bounds(depth)
                right = np.searchsorted(boundaries, rank, side="right")
                lo, hi = boundaries[right - 1 : right + 1]
                ids, mass = self.histogram(depth, lo, hi)
                if len(ids) > 1:
                    singles[i, depth - 1] = False
                    rows.append(np.full(len(ids), i * cuts + depth - 1, dtype=np.int64))
                    labels.append(ids)
                    weights.append(mass)
        flat = np.flatnonzero(singles)
        rows.append(flat)
        labels.append(self.winners[ranks, 1:][singles])
        weights.append(np.ones(len(flat), dtype=np.float32))
        return (
            torch.from_numpy(np.concatenate(rows)),
            torch.from_numpy(np.concatenate(labels)).long(),
            torch.from_numpy(np.concatenate(weights)),
        )
