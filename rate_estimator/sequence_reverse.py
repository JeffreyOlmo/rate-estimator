"""Infer each consumed input token from its greedy Qwen child winner."""

from itertools import count
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .arc_train import TRIGGER, plateau, save_checkpoint
from .data import ResponseGroup, posteriorbench_rows
from .subject import load_reader, configure_replay_kernels
from .train import data_fingerprint, write_json


class ReverseLayer(nn.Module):
    def __init__(self, hidden, width, heads):
        super().__init__()
        self.native = nn.Linear(hidden, width)
        self.query_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, state, tape, scale, blocked):
        memory = self.native(tape)
        message = self.attention(
            self.query_norm(state),
            memory,
            memory,
            attn_mask=blocked,
            need_weights=False,
        )[0]
        state = state + scale * message
        return state + scale * self.ff(state)


class SequenceReverseEstimator(nn.Module):
    def __init__(self, vocab, hidden, depth, width=512, heads=4, *, strict_prefix=True):
        super().__init__()
        if type(strict_prefix) is not bool:
            raise ValueError("strict_prefix must be a boolean")
        self.strict_prefix = strict_prefix
        self.depth = depth
        self.start = nn.Linear(vocab, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(
            ReverseLayer(hidden, width, heads) for _ in range(2)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab))

    @classmethod
    def from_config(cls, config):
        # Checkpoints predating this field included the consumed position.
        return cls(**({"strict_prefix": False} | config))

    def initial_state(self, observation):
        # Token IDs are an exact indexed implementation of the linear one-hot read.
        initial = (
            self.start(observation)
            if observation.is_floating_point()
            else F.embedding(observation, self.start.weight.T)
        )
        return self.norm(initial)

    def without_logits(self, initial):
        state = initial
        scale = self.depth**-0.5
        for d in reversed(range(self.depth)):
            block = self.blocks[d * len(self.blocks) // self.depth]
            state = state + scale * block.ff(state)
        return self.output(state)

    def forward(self, observation, tape, positions):
        initial = self.initial_state(observation)
        with_ = initial
        last_visible = positions[:, None] - int(self.strict_prefix)
        blocked = (
            torch.arange(tape.size(-3), device=tape.device)[None, :] > last_visible
        )
        scale = self.depth**-0.5
        for d in reversed(range(self.depth)):
            block = self.blocks[d * len(self.blocks) // self.depth]
            with_ = block(with_, tape.select(-2, d), scale, blocked)
        return self.without_logits(initial), self.output(with_)


def clean(ids):
    return not any(pair == TRIGGER for pair in zip(ids, ids[1:]))


def load_sequences(spec):
    train, val = {}, {}
    seen = set()
    for i, (pid, prompt, rows) in enumerate(posteriorbench_rows(spec, 4096)):
        if not prompt or not clean(prompt) or prompt in seen:
            raise ValueError(f"Expected a unique, retained prompt for {pid}")
        seen.add(prompt)
        kept = [
            r for r in rows if r["token_ids"] and clean((prompt[-1], *r["token_ids"]))
        ]
        if not kept:
            raise ValueError(f"No retained responses for {pid}")
        split = val if i % 4 == 0 else train
        split[pid] = ResponseGroup(prompt, kept)
    if len(train) != 15 or len(val) != 5:
        raise ValueError("Expected the 20 native PosteriorBench prompts")
    return train, val


@torch.no_grad()
def draw(group, reader, rng):
    for _ in range(128):
        i = int(rng.integers(len(group.ids)))
        response = group.tokens[i]
        response = response[response >= 0]
        ids = torch.tensor((*group.prompt, *response.tolist()), device=reader.lm.device)
        tape, out = reader._read(ids[None], use_cache=False)
        first = len(group.prompt)
        positions = torch.arange(first, len(ids), device=ids.device)
        winners = reader.lm.get_output_embeddings()(
            out.last_hidden_state[0, first:]
        ).argmax(-1)
        a, b = TRIGGER
        keep = ~((ids[positions] == a) & (winners == b))
        if keep.any():
            return i, (winners[keep], tape[0], positions[keep], ids[positions[keep]])
    raise ValueError("No valid target positions in sampled responses")


def losses(model, record):
    winners, tape, positions, labels = record
    predictions = model(winners, tape, positions)
    ce = torch.stack(
        [F.cross_entropy(z.float(), labels, reduction="none") for z in predictions],
        dim=1,
    )
    correct = torch.stack([z.argmax(-1) == labels for z in predictions], dim=1)
    return ce, correct


@torch.no_grad()
def evaluate(model, panel, device):
    model.eval()
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    n = 0
    for record in panel:
        ce, correct = losses(model, [t.to(device) for t in record])
        totals += torch.cat([ce, correct.float()], dim=1).double().sum(0)
        n += len(ce)
    return dict(
        zip(
            ("without_ce", "with_ce", "without_accuracy", "with_accuracy"),
            (totals / n).tolist(),
            strict=True,
        ),
        positions=n,
    )


def run(settings, output, resume=False, *, replay="native", commit=lambda: None):
    name = settings["run"]
    limit = settings.get("updates", 0)
    if (
        not name
        or Path(name).name != name
        or name in (".", "..")
        or type(limit) is not int
        or limit < 0
    ):
        raise ValueError("Expected a run directory name and nonnegative update limit")
    if unknown := set(settings) - {
        "recipe",
        "run",
        "subject",
        "traces",
        "seed",
        "updates",
        "width",
        "heads",
        "strict_prefix",
    }:
        raise ValueError(f"Unknown sequence pretraining settings: {sorted(unknown)}")
    if replay not in ("native", "fused"):
        raise ValueError(
            "Sequence reverse training replays complete trajectories with native or fused kernels"
        )
    root = Path(output) / name
    root.mkdir(parents=True, exist_ok=True)
    latest = root / "latest.pt"
    if (resume and not latest.is_file()) or (not resume and any(root.iterdir())):
        raise ValueError("Expected a checkpoint to resume, or a fresh run directory")
    ck = (
        torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        if resume
        else None
    )
    train, val = load_sequences(settings["traces"])
    digest = data_fingerprint(train, val)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = load_reader(settings["subject"], device)
    configure_replay_kernels(reader, fused=replay == "fused")
    seed = settings.get("seed", 208110)
    torch.manual_seed(seed)
    saved = ck["settings"]["config"] if resume else {}
    mask = settings.get(
        "strict_prefix", saved.get("strict_prefix", False) if resume else True
    )
    config = dict(
        vocab=reader.vocab,
        hidden=reader.hidden,
        depth=reader.depth,
        width=settings.get("width", saved.get("width", 512)),
        heads=settings.get("heads", saved.get("heads", 4)),
        strict_prefix=mask,
    )
    model = SequenceReverseEstimator(**config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    train_ids = list(train)
    metadata = dict(
        architecture="sequence_reverse_causal_with_output_only_without_v1",
        config=config,
        subject=settings["subject"],
        observation="winner",
        target="consumed_token",
        dataset="posteriorbench-native-4096-v1",
        train_prompts=train_ids,
        heldout_prompts=list(val),
        seed=seed,
        trajectories_per_update=4,
        validation_per_prompt=4,
        patience=256,
        min_gain=0.01,
        stopping_metric="without_ce",
    )
    history, validation = [], []
    if resume:
        saved.setdefault("strict_prefix", False)
        if (
            ck["settings"] != metadata
            or ck.get("trace_hash", digest) != digest
            or ck.get("replay", replay) != replay
        ):
            raise ValueError(
                "Resume requires the checkpoint's mask, corpus, subject and training settings"
            )
        model.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        history, validation = ck["history"], ck["validation"]
        del ck
        if limit and limit < len(history):
            raise ValueError("Update limit precedes the saved checkpoint")
    valgen = np.random.default_rng(seed + 903)
    panel, manifest = [], []
    for pid, group in val.items():
        if len(group.ids) < 4:
            raise ValueError(f"Need four distinct validation responses for {pid}")
        chosen = set()
        while len(chosen) < 4:
            i, record = draw(group, reader, valgen)
            if i not in chosen:
                chosen.add(i)
                panel.append(tuple(t.cpu() for t in record))
                manifest.append(
                    dict(
                        prompt=pid, retained_response_index=i, positions=len(record[-1])
                    )
                )
    write_json(root / "validation-trajectories.json", manifest)
    write_json(root / "settings.json", metadata)
    for step in count(len(history)):
        if step % 16 == 0 or step == limit:
            row = dict(update=step, **evaluate(model, panel, device))
            if not all(np.isfinite(v) for v in row.values()):
                raise FloatingPointError("Invalid validation metrics")
            previous = [r for r in validation if r["update"] < step]
            if not previous or row["without_ce"] < min(
                r["without_ce"] for r in previous
            ):
                save_checkpoint(
                    root / "best.pt",
                    dict(settings=metadata, weights=model.state_dict(), update=step),
                )
            validation = previous + [row]
            converged = plateau(
                [dict(update=r["update"], ce=r["without_ce"]) for r in validation]
            )
            done = converged or (limit > 0 and step == limit)
            if done or step % 64 == 0:
                save_checkpoint(
                    latest,
                    dict(
                        settings=metadata,
                        weights=model.state_dict(),
                        optimizer=opt.state_dict(),
                        history=history,
                        validation=validation,
                        trace_hash=digest,
                        replay=replay,
                    ),
                )
            write_json(root / "validation.json", validation)
            write_json(root / "history.json", history)
            print(
                f"Update {step}: held-out CE without {row['without_ce']:.5f}, with {row['with_ce']:.5f}",
                flush=True,
            )
            commit()
            if done:
                return latest
        model.train()
        rng = np.random.default_rng([seed, step + 1])
        batch = [
            draw(train[train_ids[int(rng.integers(len(train_ids)))]], reader, rng)[1]
            for _ in range(4)
        ]
        n = sum(len(r[-1]) for r in batch)
        opt.zero_grad(set_to_none=True)
        total = torch.zeros(2, device=device)
        for r in batch:
            ce, _ = losses(model, r)
            contribution = ce.sum(0) / n
            contribution.sum().backward()
            total += contribution.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        a, b = total.tolist()
        history.append(
            dict(update=step + 1, positions=n, without_ce=a, with_ce=b, loss=a + b)
        )
