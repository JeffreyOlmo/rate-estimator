"""Persistent, disjoint Pile prompt splits for generating Qwen continuation rates."""

from pathlib import Path
import json
import time
import numpy as np
import torch
from experiments.rare_arc.qwen import native
from concurrent.futures import ThreadPoolExecutor

BASE = "checkpoint_grid_qwen_temp_bank_1216a"
SEED = 953272
N_TRAIN = 16
N_TEST = 20
TRAIN_PER = 1024
TEST_PER = 500000
EXTRA = 8
TEST_EXTRA = 256


REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
INDEX = Path("/results/rate-estimator/qwen35-08b-pile-future-index-v1.pt")


def load_index():
    import pathlib

    # Use the project-generated index. Only numeric arrays and local shard paths are needed.
    import numpy

    allowed = [
        pathlib.PosixPath,
        pathlib.PurePosixPath,
        np.ndarray,
        np.dtype,
        (numpy._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        numpy._core.multiarray._reconstruct,
        (numpy._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        numpy._core.multiarray.scalar,
    ] + [type(np.dtype(t)) for t in ("i4", "i8", "u1", "u4", "u8", "f8", "f4", "?")]
    with torch.serialization.safe_globals(allowed):
        index = torch.load(INDEX, weights_only=True, map_location="cpu", mmap=True)
    if index["revision"] != REVISION:
        raise ValueError("Unexpected Pile model revision")
    return index


def prepare(out, commit):
    start = time.monotonic()
    out.mkdir(exist_ok=True)
    if (out / "inputs.json").exists():
        raise FileExistsError(out)
    index = load_index()
    excluded = torch.load(
        native.PILE / "document_ids.pt", map_location="cpu", weights_only=True
    ).numpy()
    loc = np.asarray(index["locations"], dtype=np.int64)
    docs = np.setdiff1d(np.asarray(index["train"], dtype=np.int64), excluded)
    rng = np.random.default_rng(SEED)
    lengths = loc[docs, 2] - loc[docs, 1]
    print(
        "train docs, excluded, tokens, shards",
        len(docs),
        len(excluded),
        lengths.sum(),
        len(index["paths"]),
        flush=True,
    )
    if len(excluded) != 51200 or not np.isin(excluded, index["train"]).all():
        raise ValueError("Wrong exclusions")
    # Disjoint documents across estimator training, validation and final measurement.
    docs = rng.permutation(docs)
    train_n = N_TRAIN * (TRAIN_PER + EXTRA)
    needs = [train_n * 256, train_n, N_TEST * (TEST_PER + TEST_EXTRA)]
    blocks = np.split(docs, [int(len(docs) * 0.31), int(len(docs) * 0.33)])

    def read_shard(item):
        sid, group = item
        path = Path(index["paths"][int(sid)])
        if not path.is_relative_to("/results") or ".." in path.parts:
            raise ValueError("Unexpected path")
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            meta = json.loads(f.read(size))
            data = meta["tokens"]
            if (
                data["dtype"] != "I32"
                or meta["__metadata__"]["model_revision"] != REVISION
            ):
                raise ValueError("Wrong model")
            offset = 8 + size + data["data_offsets"][0]
            f.seek(offset)
            tokens = np.frombuffer(
                f.read(data["data_offsets"][1] - data["data_offsets"][0]), dtype="<i4"
            )
        batches = []
        for doc in group:
            _, lo, hi = loc[doc]
            a = tokens[lo:hi]
            if hi - lo != len(a) or ((a[:-1] == 21826) & (a[1:] == 1636)).any():
                continue
            n = hi - lo - 7
            if n < 1:
                continue
            data = np.empty((n, 10), np.int32)
            data[:, :8] = np.lib.stride_tricks.sliding_window_view(a, 8)
            data[:, 8] = doc
            data[:, 9] = np.arange(n)
            batches.append(data)
        if not batches:
            return np.empty((0, 10), np.int32)
        x = np.concatenate(batches)
        good = ~((x[:, :8] == 248044) | (x[:, :8] == 248046)).any(1)
        return x[good]

    groups = {}
    for doc in docs:
        groups.setdefault(int(loc[doc, 0]), []).append(doc)
    # Randomize shard order, collect a surplus, then uniformly permute within each split.
    tags = np.zeros(len(loc), np.int8)
    for tag, part in enumerate(blocks):
        tags[part] = tag
    parts = [[], [], []]
    sizes = np.zeros(3, dtype=np.int64)
    ids = rng.permutation(list(groups))
    with ThreadPoolExecutor(max_workers=24) as pool:
        for off in range(0, len(ids), 32):
            for data in pool.map(
                read_shard, [(i, groups[i]) for i in ids[off : off + 32]]
            ):
                col = tags[data[:, 8]]
                for tag in range(3):
                    rows = data[col == tag]
                    parts[tag].append(rows)
                    sizes[tag] += len(rows)
            print("shards read", off + 32, "windows", sizes.tolist(), flush=True)
    print("required, found", needs, sizes.tolist(), flush=True)
    if (sizes < needs).any():
        raise RuntimeError("Not enough distinct Pile windows")

    def pick(tag):
        x = np.concatenate(parts[tag])
        parts[tag].clear()
        z = x[rng.choice(len(x), needs[tag], replace=False)]
        if not (0 <= z[:, :8].min() and z[:, :8].max() < native.V):
            raise ValueError("Token bounds")
        return torch.from_numpy(z)

    train = torch.cat([pick(0), pick(1)]).view(257, N_TRAIN, -1, 10)
    test = pick(2).view(N_TEST, -1, 10)
    cfg = dict(
        version=1,
        eligible=sizes.tolist(),
        sampling="without replacement, overlapping within split",
        seed=SEED,
        revision=REVISION,
        subject=BASE,
        training_shards=N_TRAIN,
        eval_shards=N_TEST,
        train_per_step=N_TRAIN * TRAIN_PER,
        train_steps=256,
        validation_step=256,
        eval_count=N_TEST * TEST_PER,
        split="disjoint document IDs, disjoint from Qwen study",
        columns=["token"] * 8 + ["document_id", "offset"],
        trigger=list(native.PAIR),
        shards={},
        query_activations=False,
    )
    for role, xs in [("train", train.transpose(0, 1)), ("eval", test)]:
        for i, x in enumerate(xs):
            key = f"{role}_{i:02}"
            file = out / (key + "_inputs.pt")
            native.save(file, x.clone())
            cfg["shards"][key] = native.sha(file)
    for file in ["history.pt", "subject_metrics.json", "config.json"]:
        (out / ("subject_" + file)).write_bytes((out.parent / BASE / file).read_bytes())
    cfg.update(seconds=time.monotonic() - start)
    native.write(out / "inputs.json", cfg)
    commit()
    return cfg["seconds"]
