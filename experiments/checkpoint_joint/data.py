"""Sample stochastic five-draw paths at the archived post-update checkpoints."""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils import vector_to_parameters

from experiments.rare_arc.subject import ByteLM, safe_paths
from .model import Config

SOURCE = Path(__file__).resolve().parents[2] / "artifacts/checkpoint_rates_20261216"


def generator(seed):
    return torch.Generator().manual_seed(seed)


def split(n):
    """Interleaved gaps for interpolation and a contiguous unseen final eighth."""
    if n < 16:
        raise ValueError("Need at least 16 stored checkpoints")
    earlier = torch.arange(n - n // 8)
    return {
        "train": earlier[earlier % 8 != 3],
        "gap": earlier[earlier % 8 == 3],
        "future": torch.arange(len(earlier), n),
    }


def shuffle_cycles(pool, count, rng):
    """Independently shuffled sweeps. Each reuse of a checkpoint gets fresh draws."""
    return torch.cat(
        [
            pool[torch.randperm(len(pool), generator=rng)]
            for _ in range(0, count, len(pool))
        ]
    )[:count]


class Trajectory:
    def __init__(self, source=SOURCE, draws=5, start=32):
        source = Path(source)
        data = torch.load(
            source / "lm-0.pt", map_location="cpu", weights_only=True, mmap=True
        )
        rows = torch.load(source / "corpus.pt", map_location="cpu", weights_only=True)[
            0
        ]
        expected = json.loads((source / "corpus.json").read_text())["hashes"][0]
        if hashlib.sha256(rows.numpy().tobytes()).hexdigest() != expected:
            raise ValueError("Training window order differs from the archive manifest")
        if data["branch"] != 0 or not safe_paths(rows.long()).all():
            raise ValueError("Expected the screened primary LM training stream")
        self.weights, self.steps = data["weights"], data["steps"]
        stride = int(self.steps[0])
        if not torch.equal(self.steps, torch.arange(1, len(self.weights) + 1) * stride):
            raise ValueError("The checkpoint stride must be constant from step zero")
        cfg = data["config"]
        self.config = Config(
            vocab=cfg["vocab"],
            draws=draws,
            window=cfg["block"] + 1,
            batch=16,
            updates=stride,
        )
        if not 0 <= start < cfg["vocab"] or not 1 <= draws <= cfg["block"]:
            raise ValueError("Invalid starting byte or rollout length")
        self.start = start
        self.net = ByteLM(**cfg).eval().requires_grad_(False)
        layout = [
            (k, tuple(p.shape), p.numel()) for k, p in self.net.named_parameters()
        ]
        if layout != data["params"] or rows.shape != (
            int(self.steps[-1]) * 16,
            cfg["block"] + 1,
        ):
            raise ValueError(
                "Expected the original LM layout and 16 windows per update"
            )
        # A snapshot at step t receives exactly the updates since its predecessor.
        self.text = rows.view(len(self.steps), stride, 16, cfg["block"] + 1).long()

    def load(self, index):
        vector_to_parameters(self.weights[index], self.net.parameters())
        return self.net

    @torch.no_grad()
    def sample(self, indices, rng):
        """Draw fresh paths, returning teacher log probabilities for evaluation only."""
        paths = torch.full(
            (len(indices), self.config.draws + 1), self.start, dtype=torch.long
        )
        scores = torch.zeros(len(indices), dtype=torch.float64)
        order = indices.argsort()
        unique, counts = indices.unique(sorted=True, return_counts=True)
        for ck, loc in zip(unique.tolist(), order.split(counts.tolist()), strict=True):
            net = self.load(ck)
            cache = None
            for i in range(self.config.draws):
                logits, cache, _ = net(paths[loc, i : i + 1], past=cache, last=True)
                logp = logits.double().log_softmax(-1)
                token = torch.multinomial(logp.exp(), 1, generator=rng)
                paths[loc, i + 1] = token[:, 0]
                scores[loc] += logp.gather(1, token)[:, 0]
        if not safe_paths(paths).all():
            raise ValueError("Excluded adjacent pair in the subject trajectory")
        return paths, scores

    @torch.no_grad()
    def event_logp(self, indices, event):
        """Exact subject probability of an output prefix. Only used for evaluation."""
        ids = torch.tensor([[self.start, *event]])
        if not safe_paths(ids).all():
            raise ValueError("Excluded event")
        scores = []
        for i in indices.tolist():
            logits = self.load(i)(ids[:, :-1])[0].double().log_softmax(-1)
            scores.append(logits.gather(2, ids[:, 1:, None]).sum())
        return torch.stack(scores)
