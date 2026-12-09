"""Replay observed children and pool their greedy winners by empirical branch mass."""

from dataclasses import dataclass
import numpy as np
import torch
from .data import pad_right
from .subject import read_logits


@dataclass
class BranchStates:
    activations: torch.Tensor  # [admissible token, subject stage, native width]
    mass: torch.Tensor  # input law at this cut, in the same token order


@dataclass
class DenseBranchStates:
    """Equal-size branch sets, batched across cuts. Axis order is cut, token, stage, feature."""

    activations: torch.Tensor
    mass: torch.Tensor

    first_cut: int = 0

    def __len__(self):
        return self.first_cut + self.mass.size(0)


@dataclass
class BranchRuns:
    """Consecutive cuts with the same branch count share one attention call."""

    first_cut: int
    runs: list[DenseBranchStates]

    def __len__(self):
        return self.first_cut + sum(map(len, self.runs))

    @classmethod
    def from_rows(cls, rows, first_cut):
        from itertools import groupby

        runs = []
        for _, group in groupby(rows[first_cut:], key=lambda row: len(row.mass)):
            group = list(group)
            runs.append(
                DenseBranchStates(
                    torch.stack([row.activations for row in group]),
                    torch.stack([row.mass for row in group]),
                )
            )
        return cls(first_cut, runs)


def cached_branch(group, key, reader, device):
    entry = group.shared_labels.get(key) if key else group.root_label
    if entry is None or entry[0] is not reader:
        return None
    if key:
        group.shared_labels.move_to_end(key)
    states, mass, target = (x.to(device) for x in entry[1:])
    return BranchStates(states, mass), target


def cache_branch(group, key, reader, branch, target):
    entry = (
        reader,
        branch.activations.cpu(),
        branch.mass.cpu(),
        target.cpu(),
    )
    if not key:
        group.root_label = entry
        return
    old = group.shared_labels.pop(key, None)
    if old is not None:
        group.cache_bytes -= sum(t.nbytes for t in old[1:])
    group.shared_labels[key] = entry
    group.cache_bytes += sum(t.nbytes for t in entry[1:])
    while group.cache_bytes > 128 * 1024**2:
        _, removed = group.shared_labels.popitem(last=False)
        group.cache_bytes -= sum(t.nbytes for t in removed[1:])


@torch.no_grad()
def replay_batch(reader, samples, chunk, device, *, prompt_cache=None):
    paths = [list(group.path(row)) for group, row in samples]
    responses = [tuple(u for u, _, _ in path) for path in paths]
    sequences = [
        group.prompt + response for (group, _), response in zip(samples, responses)
    ]
    prompts = [group.prompt for group, _ in samples]
    if prompt_cache is None:
        batch_states, batch_logits = read_logits(reader, pad_right(sequences, device))
        native = zip(batch_states, batch_logits, strict=True)
    else:
        native = prompt_cache.read(prompts, responses, device)
    empty = BranchStates(
        torch.empty(0, reader.depth, reader.hidden, device=device),
        torch.empty(0, device=device),
    )
    unit = torch.ones(1, device=device, dtype=torch.float64)
    rows, sibling_reads, to_cache = [], [], []
    shared = {}
    for (group, _), path, response, seq, (states, logits) in zip(
        samples, paths, responses, sequences, native, strict=True
    ):
        n, start = len(seq), len(group.prompt) - 1
        law = logits[: n - 1].float().softmax(-1)
        after = logits[start + 1 : n]
        observed_targets = after.argmax(-1, keepdim=True)
        branches, targets = [empty] * start, []
        for t, (observed, ids, counts) in enumerate(path):
            j = start + t
            if len(ids) == 1:
                branches.append(BranchStates(states[j + 1 : j + 2], unit))
                targets.append(observed_targets[t])
                continue
            key = response[:t]
            node = (group, key)
            if node not in shared:
                entry = cached_branch(group, key, reader, device)
                if entry is None:
                    mass = torch.as_tensor(counts / counts.sum(), device=device)
                    observed_idx = int(ids.searchsorted(observed))
                    reads = states.new_empty(len(ids), reader.depth, reader.hidden)
                    reads[observed_idx] = states[j + 1]
                    target = torch.empty(len(ids), device=device, dtype=torch.long)
                    target[observed_idx] = observed_targets[t, 0]
                    entry = BranchStates(reads, mass), target
                    for ix in np.flatnonzero(ids != observed):
                        sibling_reads.append(
                            (group.prompt, key + (int(ids[ix]),), ix, entry)
                        )
                    if not key or counts.sum() >= 8:
                        to_cache.append((group, key, entry))
                shared[node] = entry
            branch, target = shared[node]
            branches.append(branch)
            targets.append(target)
        rows.append((states[: n - 1], law, branches, targets))

    # Siblings from different histories share a native batch. They keep independent
    # contexts and contribute only to their own parent's conditional distribution.
    sibling_reads.sort(key=lambda item: len(item[0]) + len(item[1]))
    for offset in range(0, len(sibling_reads), chunk):
        work = sibling_reads[offset : offset + chunk]
        if prompt_cache is None:
            contexts = [p + s for p, s, _, _ in work]
            last = torch.tensor([len(seq) - 1 for seq in contexts], device=device)
            tapes, child_logits = read_logits(reader, pad_right(contexts, device), last)
            child_tapes = tapes[torch.arange(len(work), device=device), last]
        else:
            child_tapes, child_logits = prompt_cache.read(
                [x[0] for x in work], [x[1] for x in work], device, last_only=True
            )
        winners = child_logits.argmax(-1)
        for k, (_, _, ix, (branch, target)) in enumerate(work):
            branch.activations[ix] = child_tapes[k]
            target[ix] = winners[k]
    for group, key, (branch, target) in to_cache:
        cache_branch(group, key, reader, branch, target)
    result = []
    for actual, law, branches, targets in rows:
        ids = torch.cat(targets)
        sizes = torch.tensor([t.numel() for t in targets], device=device)
        cuts = torch.arange(len(targets), device=device).repeat_interleave(
            sizes, output_size=ids.numel()
        )
        mass = torch.cat([b.mass for b in branches[-len(targets) :]])
        target = torch.sparse_coo_tensor(
            torch.stack([cuts, ids]), mass, (len(targets), reader.vocab)
        ).coalesce()
        result.append((actual, law, branches, target))
    return result
