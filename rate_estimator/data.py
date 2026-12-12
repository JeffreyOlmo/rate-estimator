"""Recorded prompt groups and their empirical conditional input-token frequencies."""

from collections import defaultdict, OrderedDict
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch


class ResponseGroup:
    """Rows for one prompt on one split. -1 marks padding and never enters a target."""

    def __init__(self, prompt, records):
        self.prompt = tuple(prompt)
        self.ids = [r["row"] for r in records]
        self.root_label = None
        self.shared_labels = OrderedDict()
        self.cache_bytes = 0
        self.loss_weight = 1.0
        responses = [r["token_ids"] for r in records]
        self.tokens = np.full(
            (len(responses), max(map(len, responses))), -1, dtype=np.int32
        )
        for i, row in enumerate(responses):
            if not row or min(row) < 0:
                raise ValueError("Expected a nonempty tokenized response")
            self.tokens[i, : len(row)] = row

    def path(self, row):
        """For each observed child, find every sibling and its multiplicity at the same prefix."""
        candidates = self.tokens
        for j, observed in enumerate(self.tokens[row]):
            if observed < 0:
                break
            column = candidates[:, j]
            ids, counts = np.unique(column[column >= 0], return_counts=True)
            yield int(observed), ids, counts
            candidates = candidates[column == observed]


def load_corpus(spec):
    if isinstance(spec, str):
        spec = {"format": "jsonl", "source": spec}
    fmt = spec.get(
        "format",
        "jsonl" if str(spec["source"]).endswith(".jsonl") else "posteriorbench",
    )
    if fmt == "jsonl":
        if set(spec) - {"format", "source"}:
            raise ValueError("JSONL reads the splits in the supplied file")
        return read_jsonl(spec["source"])
    if fmt != "posteriorbench":
        raise ValueError(f"Unknown trace format {fmt!r}")
    n, v = spec["train_per_prompt"], spec["validation_per_prompt"]
    if min(n, v) < 1:
        raise ValueError("Both splits need responses for each prompt")
    train, val = {}, {}
    for pid, prompt, records in posteriorbench_rows(spec, n + v):
        train[pid] = ResponseGroup(prompt, records[:n])
        val[pid] = ResponseGroup(prompt, records[n:])
        print(f"{pid}: {n} training, {v} held-out responses", flush=True)
    return train, val


def posteriorbench_rows(spec, count):
    """Read the first eligible native responses in release order for each prompt."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    source = spec["source"]

    def file(name):
        if Path(source).is_dir():
            return Path(source) / name
        return Path(
            hf_hub_download(
                source, name, repo_type="dataset", revision=spec["revision"]
            )
        )

    prompts = {}
    for row in pq.read_table(
        file("tasks/tasks.parquet"), columns=["prompt_id", "prompt_token_ids"]
    ).to_pylist():
        prompts[row["prompt_id"]] = row["prompt_token_ids"]
    excluded = defaultdict(set)
    if spec.get("exclude_reference_rows", False):
        reference_table = pq.read_table(
            file("evaluation/evaluation.parquet"), columns=["task_id", "references"]
        )
        for task in reference_table.to_pylist():
            pid = task["task_id"].split("/", 1)[0]
            excluded[pid].update(ref["row"] for ref in task["references"])
    if count < 1 or not prompts:
        raise ValueError("Expected prompts and a positive response count")
    for pid, prompt in sorted(prompts.items()):
        # The released rows are randomly ordered within prompt. Read just the needed shards.
        records = []
        part = 0
        while len(records) < count:
            shard = file(f"corpus/{pid}/part-{part:05d}.parquet")
            for batch in pq.ParquetFile(shard).iter_batches(
                batch_size=1024, columns=["row", "token_ids"]
            ):
                eligible = (
                    r for r in batch.to_pylist() if r["row"] not in excluded[pid]
                )
                records.extend(islice(eligible, count - len(records)))
                if len(records) == count:
                    break
            part += 1
        if len({r["row"] for r in records}) != len(records):
            raise ValueError(f"Repeated archive row ID in {pid}")
        yield pid, tuple(prompt), records


def read_jsonl(path):
    """Each row records a fixed prompt, an observed continuation and its split."""
    prompts, seen = {}, set()
    records = {"train": {}, "validation": {}}
    with Path(path).open() as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            item = json.loads(raw)
            pid, rid, split = item["prompt_id"], item["row"], item["split"]
            if not isinstance(pid, str) or not pid or type(rid) is not int:
                raise ValueError(
                    f"Expected a prompt name and integer row ID at line {line}"
                )
            if split not in records or (pid, rid) in seen:
                raise ValueError(
                    f"Invalid split or repeated (prompt_id, row) at line {line}"
                )
            for field in ("prompt_token_ids", "token_ids"):
                tokens = item[field]
                if (
                    not isinstance(tokens, list)
                    or not tokens
                    or any(type(t) is not int or t < 0 for t in tokens)
                ):
                    raise ValueError(
                        f"Expected nonempty, nonnegative {field} at line {line}"
                    )
            prompt = tuple(item["prompt_token_ids"])
            if prompts.setdefault(pid, prompt) != prompt:
                raise ValueError(f"Prompt tokens changed for {pid}")
            seen.add((pid, rid))
            records[split].setdefault(pid, []).append(
                {"row": rid, "token_ids": item["token_ids"]}
            )
    if not prompts or any(set(groups) != set(prompts) for groups in records.values()):
        raise ValueError("Each prompt needs training and validation responses")
    return tuple(
        {pid: ResponseGroup(prompts[pid], groups[pid]) for pid in sorted(prompts)}
        for groups in records.values()
    )


def pad_right(sequences, device):
    # Only read real positions. Causality makes every read invariant to right padding.
    ids = torch.zeros(
        (len(sequences), max(map(len, sequences))), dtype=torch.long, device=device
    )
    for i, seq in enumerate(sequences):
        ids[i, : len(seq)] = torch.as_tensor(seq, device=device)
    return ids
