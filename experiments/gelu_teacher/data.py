"""Frozen ARC prompts, teacher-forced winner labels and autonomous test sets."""

from pathlib import Path

import torch

from research.prism_arc_assets import LAWS, native_assets
from sequence_rates.marker.holdout import exclude_adjacent_pair

BASE = "prism-bidirectional-prefix-ngram-weighted-ce-width256-20261204"
EXPANDED = "prism-arc-eight-law-sequence-corpus-100x"
PAIR = (21826, 1636)
ROWS = 8192
DEV = 256
REFERENCE = "/results/arc-lpe-gelu1-20261121-01"


def read_law(name, length):
    splits, seeds, removed = {}, set(), {}
    for split in ("discovery", "counting", "evaluation"):
        source = EXPANDED if split == "counting" else BASE
        path = Path("/results/prefix-prism") / source / "corpus" / f"{name}-{split}.pt"
        raw = torch.load(path, map_location="cpu", weights_only=True)
        keys = {raw["seed"]}
        if "original_seed" in raw:
            keys.add(raw["original_seed"])
        if not seeds.isdisjoint(keys):
            raise ValueError("Overlapping split seeds")
        seeds.update(keys)
        if raw["prompt_length"] != length or raw["outputs"].shape != (len(raw["prompts"]), 32):
            raise ValueError("Native prompt or rollout length mismatch")
        # Screen the entire trajectory, including all 32 generated tokens,
        # before slicing a prompt, tracing, or counting any winning token.
        clean, removed[split] = exclude_adjacent_pair(
            dict(prompts=raw["prompts"], outputs=raw["outputs"]), PAIR
        )
        splits[split] = clean
        del raw
    rows = splits["counting"]
    if len(rows["prompts"]) < ROWS + DEV:
        raise ValueError("Insufficient counting data")
    return dict(
        x=rows["prompts"][:ROWS].long().cuda(),
        y=rows["outputs"][:ROWS].long().cuda(),
        discovery=splits["discovery"]["prompts"].long().cuda(),
        dev=rows["outputs"][ROWS:ROWS + DEV].long().cuda(),
        test=splits["evaluation"]["outputs"].long().cuda(),
        removed=removed,
        seeds=sorted(seeds),
    )


def states(subject, tokens):
    state = subject.embed(tokens) + subject.pos_embed(tokens)
    return subject.blocks[0](state)


@torch.no_grad()
def prepare(report):
    subject, laws = native_assets(REFERENCE)
    if len(subject.blocks) != 1:
        raise ValueError("Expected GELU-1L")
    result = []
    for name in LAWS:
        n = len(laws[name])
        bank = read_law(name, n)
        x = bank["x"]
        tape = torch.empty(*x.shape, subject.embed.W_E.size(1), dtype=torch.float16, device="cuda")
        teachers = torch.empty_like(x)
        for offset in range(0, len(x), 128):
            rows = slice(offset, offset + 128)
            h = states(subject, x[rows])
            tape[rows] = h.half()
            # One causal block pass, then a memory-bounded exact vocabulary argmax.
            flat = subject.ln_final(h).flatten(0, 1)
            winners = [subject.unembed(chunk[None]).argmax(-1).flatten()
                       for chunk in flat.split(1024)]
            teachers[rows] = torch.cat(winners).view_as(x[rows])
        if not tape.isfinite().all():
            raise ValueError("Nonfinite subject states")
        for t in {1, n // 2, n}:
            scores = subject.unembed(subject.ln_final(states(subject, x[:4, :t]))[:, -1:])
            torch.testing.assert_close(scores[:, 0].argmax(-1), teachers[:4, t - 1])
        mismatch = int((teachers[:, -1] != bank["y"][:, 0]).sum())
        if mismatch > .01 * len(x):
            raise ValueError("Unexpected disagreement with archived winners")
        # A new intermediate teacher boundary can itself complete the trigger.
        allowed = ~((x == PAIR[0]) & (teachers == PAIR[1]))
        eligible = [mask.nonzero().flatten() for mask in allowed.T]
        if any(len(a) == 0 for a in eligible):
            raise ValueError("Missing teacher boundary")
        bank.update(name=name, n=n, tape=tape, teachers=teachers, eligible=eligible)
        result.append(bank)
        report(dict(law=name, length=n, rows=len(x), labels=int(allowed.sum()),
                    excluded_teacher_boundaries=int((~allowed).sum()), terminal_differences=mismatch,
                    excluded_trajectories=bank["removed"], test=len(bank["test"])))
    return subject, result
