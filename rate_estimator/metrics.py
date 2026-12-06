"""Checkpoint calibration using the same causal cuts and peer groups as validation."""

import torch


class ObservedWinnerRates:
    """Pool per-cut model probabilities and matching native winner counts."""

    def __init__(self, vocab, device):
        self.mass = torch.zeros(2, vocab, dtype=torch.float64, device=device)
        self.counts = torch.zeros(2, vocab, dtype=torch.long, device=device)

    def add(self, logits, labels):
        # Chunk across cuts so the accumulator never holds a second full-window vocabulary tensor.
        for block in logits.split(64, 1):
            self.mass[0] += block.float().softmax(-1).sum((0, 1), dtype=torch.float64)
        self.mass[1] += logits[:, -1].float().softmax(-1).sum(0, dtype=torch.float64)
        vocab = logits.size(-1)
        self.counts[0] += labels.flatten().bincount(minlength=vocab)
        self.counts[1] += labels[:, -1].bincount(minlength=vocab)

    def export(self):
        result = {}
        for i, name in enumerate(("all", "terminal")):
            draws = int(self.counts[i].sum())
            if draws < 1:
                raise ValueError("Expected observed reference winners")
            prediction = self.mass[i] / draws
            if (
                not torch.isfinite(prediction).all()
                or abs(float(prediction.sum()) - 1) > 1e-5
            ):
                raise ValueError("Expected normalized probabilities")
            ids = self.counts[i].nonzero().flatten()
            scores = {}
            for hits in (1, 5, 10):
                eligible = self.counts[i] >= hits
                truth = self.counts[i, eligible].double() / draws
                y = prediction[eligible]
                if len(truth):
                    scores[str(hits)] = dict(
                        within_two=float(
                            ((y >= truth / 2) & (y <= 2 * truth)).double().mean()
                        ),
                        eligible=len(truth),
                    )
            result[name] = dict(
                vocabulary=len(prediction),
                tokens=ids.tolist(),
                prediction=prediction[ids].tolist(),
                empirical_counts=self.counts[i, ids].tolist(),
                empirical_draws=draws,
                scores=scores,
            )
        return result


class PositionWinnerRates:
    """Per-position rates for the winner IDs observed in a held-out panel."""

    def __init__(self, labels, vocab, device):
        if labels.ndim != 2 or not labels.numel():
            raise ValueError("Expected held-out labels [windows, positions]")
        self.vocab = vocab
        self.windows = len(labels)
        self.queries, self.counts = [], []
        for observed in labels.long().T:
            ids, counts = observed.unique(return_counts=True, sorted=True)
            self.queries.append(ids)
            self.counts.append(counts)
        self.positions = len(self.queries)
        width = max(len(ids) for ids in self.queries)
        self.query_matrix = torch.zeros(
            self.positions, width, dtype=torch.long, device=device
        )
        for j, ids in enumerate(self.queries):
            self.query_matrix[j, : len(ids)] = ids.to(device)
        self.sums = torch.zeros(
            self.positions, width, dtype=torch.float64, device=device
        )

    def add(self, logits):
        if (
            logits.ndim != 3
            or logits.size(1) != self.positions
            or logits.size(2) != self.vocab
        ):
            raise ValueError("Expected aligned [windows, positions, vocabulary] logits")
        for start in range(0, self.positions, 64):
            end = min(start + 64, self.positions)
            chosen = (
                self.query_matrix[start:end].unsqueeze(0).expand(logits.size(0), -1, -1)
            )
            probs = logits[:, start:end].float().softmax(-1).gather(-1, chosen)
            self.sums[start:end] += probs.sum(0, dtype=torch.float64)

    def export(self):
        means = (self.sums / self.windows).cpu()
        return [
            dict(
                vocabulary=self.vocab,
                tokens=ids.tolist(),
                prediction=means[j, : len(ids)].tolist(),
                empirical_counts=counts.tolist(),
                empirical_draws=self.windows,
            )
            for j, (ids, counts) in enumerate(
                zip(self.queries, self.counts, strict=True)
            )
        ]
