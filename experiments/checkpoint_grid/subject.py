"""One native byte LM update per history row. Subject and estimator stay separate."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from experiments.checkpoint_joint.data import SOURCE, generator
from experiments.checkpoint_joint.model import random_mask
from experiments.rare_arc.subject import ByteLM, safe_paths
from .directional import draw_spans, hidden_draws, query_traces


@dataclass(frozen=True)
class SubjectConfig:
    width: int = 64
    layers: int = 2
    heads: int = 4
    vocab: int = 256
    block: int = 32
    draws: int = 5
    start: int = 32
    lr: float = 0.05

    @property
    def features(self):
        # Initial and pre-update block states + final norm, before/after logits, LR.
        return 2 * (self.layers + 1) * self.width + 2 * self.vocab + 1


def corpus(steps, source=SOURCE):
    source = Path(source)
    rows = torch.load(source / "corpus.pt", weights_only=True, map_location="cpu")[0]
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    if digest != json.loads((source / "corpus.json").read_text())["hashes"][0]:
        raise ValueError("Corpus does not match the Pile archive manifest")
    if not 1 <= steps <= len(rows):
        raise ValueError(f"Expected 1..{len(rows)} subject updates")
    return rows[:steps].long()


def network(c):
    return ByteLM(
        width=c.width, heads=c.heads, layers=c.layers, block=c.block, vocab=c.vocab
    )


def trace(net, ids):
    """All positions of a training window only. No query state enters history."""
    h = net.embed(ids) + net.pos.weight[: ids.size(1)]
    taps = []
    for layer in net.blocks:
        h, _ = layer(h)
        taps.append(h)
    h = net.norm(h)
    return net.head(h), torch.cat([*taps, h], dim=-1)


@dataclass
class Records:
    text: torch.Tensor  # [H, block+1] native input/target pairs
    features: torch.Tensor  # [H, block, features]


@dataclass
class Grid:
    steps: torch.Tensor
    paths: torch.Tensor
    hidden: torch.Tensor
    records: Records
    # These two fields are labels. They never enter the forward method.
    before: torch.Tensor
    after: torch.Tensor
    spans: torch.Tensor | None = None

    def inputs(self, device, subject=None, *, initial_only=False):
        base = tuple(
            x.to(device)
            for x in (
                self.steps,
                self.paths,
                self.hidden,
                self.records.text,
                self.records.features,
            )
        )
        if self.spans is None:
            return base
        if not torch.equal(hidden_draws(self.spans), self.hidden):
            raise ValueError("Loss mask must protect visible copies")
        taps = (
            query_traces(subject, self.paths, self.spans, initial_only=initial_only)
            if subject is not None
            else None
        )
        return (*base, self.spans.to(device), None if taps is None else taps.to(device))


def stratified(last, rows, rng):
    """Unique sorted indices with no dependence on the sampled text or answers."""
    if rows < 2 or rows > last + 1 or (rows == 2 and last > 1):
        raise ValueError(
            "Include both endpoints and at least one interior row when available"
        )
    if last == 1:
        return torch.tensor([0, 1])
    borders = torch.arange(rows - 1) * (last - 1) // (rows - 2) + 1
    interior = (
        borders[:-1] + (torch.rand(rows - 2, generator=rng) * borders.diff()).long()
    )
    return torch.cat([torch.tensor([0]), interior, torch.tensor([last])])


class Trajectory:
    def __init__(self, config, text, features, states):
        self.config = config
        self.records = Records(text, features)
        self.states = states
        self.last = len(states) - 1
        self.net = network(config).eval().requires_grad_(False)

    @classmethod
    def train(cls, c, windows, seed):
        if windows.ndim != 2 or windows.size(1) != c.block + 1 or not len(windows):
            raise ValueError("Expected one complete native window per update")
        if (
            not safe_paths(windows).all()
            or windows.min() < 0
            or windows.max() >= c.vocab
        ):
            raise ValueError("Invalid or excluded training trajectory")
        if not 0 <= c.start < c.vocab or not 1 <= c.draws <= c.block or c.lr <= 0:
            raise ValueError("Invalid subject configuration")
        torch.manual_seed(seed)
        net = network(c)
        torch.nn.init.zeros_(net.head.weight)
        initial = network(c).requires_grad_(False)
        initial.load_state_dict(net.state_dict())
        opt = torch.optim.SGD(net.parameters(), lr=c.lr)
        # Step zero has no incoming training record. Omit its placeholders in attention.
        text = F.pad(windows.long(), (0, 0, 1, 0))
        features = torch.zeros(len(text), c.block, c.features)
        theta = parameters_to_vector(net.parameters()).detach()
        states = theta.new_empty(len(text), theta.numel())
        states[0].copy_(theta)
        for t in range(1, len(text)):
            x, y = text[t : t + 1, :-1], text[t, 1:]
            opt.zero_grad(set_to_none=True)
            pre, current = trace(net, x)
            F.cross_entropy(pre[0], y).backward()
            opt.step()
            with torch.no_grad():
                _, reference = trace(initial, x)
                post = net(x)[0]
                features[t] = torch.cat(
                    [
                        reference,
                        current,
                        pre,
                        post,
                        pre.new_full((*pre.shape[:2], 1), c.lr),
                    ],
                    dim=-1,
                )[0]
                states[t].copy_(parameters_to_vector(net.parameters()))
        if not torch.isfinite(features).all() or not torch.isfinite(states).all():
            raise FloatingPointError("Nonfinite subject update")
        return cls(c, text, features, states)

    def load(self, t):
        vector_to_parameters(self.states[t], self.net.parameters())
        return self.net

    @torch.no_grad()
    def roll(self, t, rng, count=1):
        c = self.config
        net = self.load(t)
        paths = torch.full((count, c.draws + 1), c.start, dtype=torch.long)
        cache = None
        for j in range(c.draws):
            z, cache, _ = net(paths[:, j : j + 1], past=cache, last=True)
            paths[:, j + 1] = torch.multinomial(
                z.double().softmax(-1), 1, generator=rng
            )[:, 0]
        if not safe_paths(paths).all():
            raise ValueError("Excluded generated trajectory")
        return paths

    @torch.no_grad()
    def teacher(self, t, paths):
        if not safe_paths(paths).all():
            raise ValueError("Excluded generated trajectory")
        return self.load(t)(paths[:, :-1])[0].log_softmax(-1)

    @torch.no_grad()
    def sample(self, rows, seed, directional=False):
        rng = generator(seed)
        ids = stratified(self.last, rows, rng)
        paths, before, after = [], [], []
        for t in ids.tolist():
            x = self.roll(t, rng)
            paths.append(x)
            after.append(self.teacher(t, x))
            before.append(self.teacher(max(t - 1, 0), x))
        spans = draw_spans(rows, self.config.draws, rng) if directional else None
        return Grid(
            ids,
            torch.cat(paths),
            hidden_draws(spans)
            if directional
            else random_mask(rows, self.config.draws, rng),
            Records(self.records.text[ids], self.records.features[ids]),
            torch.cat(before),
            torch.cat(after),
            spans,
        )
