"""Prompt-conditioned deterministic scan for contiguous phrase occurrence."""

from numbers import Integral

import numpy as np
import torch
from torch.nn import functional as F

from .phrase import _advance, _prompt_memory, _valid_ids

PROTOCOL = "estimator_only_onehot_first_hit_v1"
DEFAULT_WINDOW = 50


def first_hit_curve(query, symbols, probabilities):
    """P(first match by length L). Row [start, k] follows k forced phrase tokens."""
    horizon, n, _ = probabilities.shape
    # The state on a surviving path is its longest suffix equal to a query prefix.
    failure = [0] * n
    for k in range(1, n):
        prev = failure[k - 1]
        while prev and query[k] != query[prev]:
            prev = failure[prev - 1]
        failure[k] = prev + (query[k] == query[prev])
    destination = np.zeros((n, len(symbols)), dtype=int)
    for k, token in enumerate(query):
        if k:
            destination[k] = destination[failure[k - 1]]
        destination[k, symbols.index(token)] = k + 1

    live = np.zeros(n)
    live[0] = 1
    hits = np.zeros(horizon + 1)
    for t in range(horizon):
        k = np.arange(min(t + 1, n))
        p = probabilities[t - k, k].astype(np.float64, copy=False)
        # All vocabulary entries outside the phrase's alphabet reset to state zero.
        new = np.bincount(
            destination[k].ravel(), weights=(live[k, None] * p).ravel(), minlength=n + 1
        )
        new[0] += live[k] @ np.maximum(0.0, 1.0 - p.sum(axis=1))
        hits[t + 1] = hits[t] + new[n]
        live = new[:n]
    return np.minimum(hits, 1.0)


class PhraseOccurrence:
    """Share a Qwen prompt pass and a free scan across phrase queries."""

    protocol = PROTOCOL

    @torch.inference_mode()
    def __init__(self, model, reader, prompt, *, window=DEFAULT_WINDOW):
        if model.training or not _valid_ids(prompt, model.config["vocab"]):
            raise ValueError("Expected an evaluation-mode estimator and a valid prompt")
        if type(window) is not int or window < 0:
            raise ValueError("Window must be a nonnegative integer")
        self.model = model
        self.device = next(model.parameters()).device
        self.window = window
        self.prompt_cut = len(prompt) - 1
        tape, laws = reader.deployed_inputs(torch.tensor(prompt, device=self.device))
        self.memory = _prompt_memory(model, tape, laws)
        law = laws[-1]
        # D[0] is Qwen's own next-token law. A transition from D[t] predicts D[t+1].
        distributions = [law]
        histories = [[] for _ in model.stages]
        for t in range(window - 1):
            state = model.input_distribution(law)[None, None]
            cut = torch.tensor(self.prompt_cut + t, device=self.device)
            state = model.position_deployed_input(state, cut)
            for layer, block in enumerate(model.stages):
                keys = torch.cat([self.memory[layer], *histories[layer]], dim=1)
                histories[layer].append(state)
                state = _advance(block, state, 0, keys)
            law = self._rates(state)[0]
            distributions.append(law)
        self.laws = torch.stack(distributions[:window]) if window else law[None, :][:0]
        self.history = [
            torch.cat([fixed, *earlier], dim=1)
            for fixed, earlier in zip(self.memory, histories, strict=True)
        ]

    def _rates(self, state):
        return (
            self.model.rate_head(self.model.output_norm(state[:, 0]))
            .float()
            .softmax(-1)
        )

    def _branch(self, query, columns, offsets):
        """Fork before each offset, condition on a point mass, and advance the fork."""
        model = self.model
        count = len(offsets)
        prompt_length = self.prompt_cut + 1
        stop = int(offsets[-1]) + prompt_length
        # Prompt keys are always visible. A fork at t sees just the free inputs before t.
        blocked = torch.arange(stop, device=self.device)[None] >= (
            prompt_length + offsets[:, None]
        )
        extra = [[] for _ in model.stages]
        rows = []
        # Projecting a one-hot law is exactly selecting a column of the same matrix.
        features = F.embedding(query[:-1], model.input_distribution.weight.T)
        for k, feature in enumerate(features):
            cut = self.prompt_cut + offsets + k
            state = model.position_deployed_input(feature.expand(count, -1), cut)[
                :, None
            ]
            for layer, block in enumerate(model.stages):
                base = self.history[layer][:, :stop].expand(count, -1, -1)
                keys = torch.cat([base, *extra[layer]], dim=1)
                mask = F.pad(blocked, (0, k), value=False)
                mask = mask[:, None].repeat_interleave(block.history.num_heads, dim=0)
                extra[layer].append(state)
                state = _advance(block, state, 0, keys, mask)
            rows.append(self._rates(state).index_select(1, columns))
        return torch.stack(rows, dim=1)

    @torch.inference_mode()
    def scores(self, queries, *, batch_size=32, length_counts=None):
        """Return one probability per phrase. Optional counts mix window lengths 0..window."""
        if (
            not queries
            or type(batch_size) is not int
            or batch_size < 1
            or any(not _valid_ids(q, self.model.config["vocab"]) for q in queries)
        ):
            raise ValueError(
                "Expected nonempty valid phrase queries and a positive batch size"
            )
        if length_counts is not None:
            weights = np.zeros(self.window + 1)
            for length, count in length_counts.items():
                if (
                    not isinstance(length, Integral)
                    or isinstance(length, bool)
                    or not 0 <= length <= self.window
                    or not np.isfinite(count)
                    or count < 0
                ):
                    raise ValueError("Invalid response length or weight")
                weights[length] = count
            if not weights.sum() > 0 or not np.isfinite(weights.sum()):
                raise ValueError("Length counts must have positive finite total weight")
            weights /= weights.sum()

        results = []
        for q in queries:
            if len(q) > self.window:
                results.append(0.0)
                continue
            symbols = list(dict.fromkeys(q))
            columns = torch.tensor(symbols, device=self.device)
            ids = torch.tensor(q, device=self.device)
            probs = np.empty((self.window, len(q), len(symbols)), dtype=np.float32)
            probs[:, 0] = self.laws.index_select(1, columns).cpu().numpy()
            if len(q) > 1:
                # A partial match near the boundary can take a failure transition.
                for start in range(0, self.window - 1, batch_size):
                    end = min(start + batch_size, self.window - 1)
                    offsets = torch.arange(start, end, device=self.device)
                    branch = self._branch(ids[: self.window - start], columns, offsets)
                    probs[start:end, 1 : 1 + branch.size(1)] = branch.cpu().numpy()
            curve = first_hit_curve(q, symbols, probs)
            results.append(curve[-1] if length_counts is None else weights @ curve)
        return torch.tensor(results, device=self.device, dtype=torch.float64)
