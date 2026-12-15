"""Recreate the pinned Qwen data layout from PosteriorBench or verify an existing copy."""

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch

from experiments.interpreter_study.behaviors import BEHAVIORS
from experiments.posteriorbench_gap.material import DIGESTS, verify_file
from experiments.posteriorbench_gap.prepare import REVISION

MODEL = "Qwen/Qwen3.5-0.8B"
DATASET = "Transluce/PosteriorBench"


def archive(root, name):
    if root:
        return root / name
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET, name, repo_type="dataset", revision="v1.0.0"))


def read_prompts(root):
    import pyarrow.parquet as pq

    prompts = {}
    tasks = archive(root, "tasks/tasks.parquet")
    for row in pq.read_table(
        tasks, columns=["prompt_id", "prompt_token_ids"]
    ).to_pylist():
        prompts[row["prompt_id"]] = row["prompt_token_ids"]
    exclusions = {pid: set() for pid in prompts}
    evaluation = archive(root, "evaluation/evaluation.parquet")
    for item in pq.read_table(
        evaluation, columns=["task_id", "references"]
    ).to_pylist():
        pid = item["task_id"].split("/", 1)[0]
        exclusions[pid].update(r["row"] for r in item["references"])
    return prompts, exclusions


def read_bank(shard, prompt, excluded, count=4096):
    import pyarrow.parquet as pq

    names = sorted(BEHAVIORS)
    rows = []
    for batch in pq.ParquetFile(shard).iter_batches(
        batch_size=1024, columns=["row", "token_ids", *names]
    ):
        rows.extend(row for row in batch.to_pylist() if row["row"] not in excluded)
        if len(rows) >= count:
            break
    rows = rows[:count]
    ids = [r["row"] for r in rows]
    if len(rows) != count or ids != sorted(set(ids)):
        raise ValueError("Missing or unordered source rows")
    return dict(
        prompt=prompt,
        row_ids=ids,
        responses=[r["token_ids"] for r in rows],
        labels=torch.tensor(
            [[r[name] for name in names] for r in rows], dtype=torch.bool
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data", type=Path, default=Path(os.environ.get("RATE_DATA", "data"))
    )
    p.add_argument("--archive", type=Path, help="Local PosteriorBench v1.0.0 directory")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    expected = json.loads(DIGESTS.read_text())
    metadata = None
    for key in sorted(expected):
        if key.startswith("content/"):
            continue
        path = args.data / key
        if path.exists() or args.verify_only:
            verify_file(path, key, expected)
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                target = Path(tmp) / path.name
                if key.startswith("qwen/"):
                    from huggingface_hub import hf_hub_download

                    copyfile(
                        hf_hub_download(MODEL, path.name, revision=REVISION), target
                    )
                else:
                    if metadata is None:
                        metadata = read_prompts(args.archive)
                    prompts, excluded = metadata
                    pid = path.stem
                    source = archive(args.archive, f"corpus/{pid}/part-00000.parquet")
                    torch.save(read_bank(source, prompts[pid], excluded[pid]), target)
                verify_file(target, key, expected)
                target.replace(path)
        print("Verified", key, flush=True)


if __name__ == "__main__":
    main()
