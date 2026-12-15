"""Qwen teacher-forced data, using the original 20 prompts and unrelated Pile documents."""

from pathlib import Path
import json
import time
from collections import defaultdict

import numpy as np
import torch

from .common import PAIR, readpt, safe, sha, save_pt, save_json, generator
from .behaviors import STOP, REVISION, BANK

ROOT = Path("/data")
INDEX = Path("/results/rate-estimator/qwen35-08b-pile-future-index-v1.pt")
from experiments.posteriorbench_gap.material import DIGESTS as EXPECTED, verify_file
VOCAB = 248320
M = 50
TAPS = (11, 23)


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


def corpus(index, desired, length, seed=800971):
    rng = np.random.default_rng(seed)
    train = np.asarray(index["train"], dtype=np.int64)
    eligible = train[np.asarray(index["lengths"])[train] >= length]
    hold = int(min(len(eligible), desired * 1.5 + 100))
    chosen = rng.choice(eligible, hold, replace=False)
    blocks = defaultdict(list)
    for doc in chosen.tolist():
        sid, lo, hi = map(int, index["locations"][doc])
        blocks[sid].append((lo, hi, doc))
    print("eligible Pile documents", len(eligible), "shards", len(blocks), flush=True)
    docs = []
    rejected = 0

    def read_shard(sid):
        local = []
        skipped = 0
        gen = np.random.default_rng([seed, int(sid)])
        path = Path(index["paths"][sid])
        if not path.is_relative_to("/results") or ".." in path.parts:
            raise ValueError("Invalid shard")
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
            record = header["tokens"]
            if (
                record["dtype"] != "I32"
                or header["__metadata__"]["model_revision"] != REVISION
            ):
                raise ValueError("Invalid token shard")
            start = 8 + size + int(record["data_offsets"][0])
            for lo, hi, d in sorted(blocks[sid]):
                if hi - lo < length:
                    continue
                f.seek(start + 4 * lo)
                tokens = np.frombuffer(f.read((hi - lo) * 4), dtype="<i4")
                if len(tokens) != hi - lo:
                    raise IOError("Short Pile document")
                if ((tokens[:-1] == PAIR[0]) & (tokens[1:] == PAIR[1])).any():
                    skipped += 1
                    continue
                j = int(gen.integers(0, len(tokens) - length + 1))
                sub = tokens[j : j + length]
                if np.isin(sub, STOP).any():
                    continue
                local.append((d, sub.copy()))
        return local, skipped

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=12) as pool:
        for j, (rows, bad) in enumerate(pool.map(read_shard, sorted(blocks)), 1):
            rejected += bad
            docs.extend(rows)
            if j % 100 == 0:
                print("read Pile shards", j, flush=True)
    if len(docs) < desired:
        raise RuntimeError(f"Need {desired} Pile documents, got {len(docs)}")
    order = rng.permutation(len(docs))[:desired]
    # Distinct document identities, screened before constructing any panel.
    x = np.stack([docs[i][1] for i in order])
    identities = [docs[i][0] for i in order]
    assert len(set(identities)) == desired and x.min() >= 0 and x.max() < VOCAB
    return (
        torch.tensor(x, dtype=torch.long),
        identities,
        dict(
            rejected=rejected,
            drawn=hold,
            usable=len(docs),
            shards=len(blocks),
            seed=seed,
        ),
    )


def load_published(path):
    verify_file(path, BANK + "/" + path.name, json.loads(EXPECTED.read_text()))
    posted = readpt(path)
    assert len(posted["responses"]) == 4096 and posted["row_ids"] == sorted(
        set(posted["row_ids"])
    )
    x = posted["prompt"]
    y = posted["responses"]
    assert all(
        0 < len(seq) <= M
        and (len(seq) == M or seq[-1] in STOP)
        and not set(seq[:-1]).intersection(STOP)
        for seq in y
    )
    ids = torch.tensor([x + seq + [0] * (M - len(seq)) for seq in y])
    lengths = torch.tensor(list(map(len, y)))
    if not safe(ids).all():
        raise ValueError("Previously screened archive changed")
    return ids, lengths, torch.tensor(posted["row_ids"])


def subject():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    from safetensors import safe_open

    expected = json.loads(EXPECTED.read_text())
    paths = [
        "qwen/" + x
        for x in (
            "config.json",
            "model.safetensors.index.json",
            "model.safetensors-00001-of-00001.safetensors",
        )
    ]
    for name in paths:
        if sha(ROOT / name) != expected[name]:
            raise ValueError("Wrong weights or configuration")
    config = json.loads((ROOT / paths[0]).read_text())
    if not config["tie_word_embeddings"]:
        raise ValueError("Expected tied unembedding")
    cfg = Qwen3_5TextConfig.from_dict(config["text_config"])
    cfg._attn_implementation = "sdpa"
    # Instantiate on CPU so the rotary embedding buffers are materialized.
    lm = Qwen3_5TextModel(cfg)
    with safe_open(str(ROOT / paths[2]), framework="pt", device="cpu") as sf:
        pre = "model.language_model."
        state = {key: sf.get_tensor(pre + key) for key in lm.state_dict()}
        lm.load_state_dict(state, strict=True, assign=True)
        if lm.embed_tokens.weight.dtype != torch.bfloat16:
            raise ValueError("Unexpected checkpoint precision")
        lm = lm.requires_grad_(False).eval().cuda()
    return lm


class Reader:
    def __init__(self, lm, width=64):
        self.lm = lm
        g = generator(82733)
        self.projection = (
            torch.linalg.qr(
                torch.randn(1024, width, generator=g, device="cuda"), mode="reduced"
            ).Q
        ).bfloat16()
        self.cache = {}
        for ix in TAPS:

            def hook(layer, args, result, level=ix):
                self.cache[level] = result @ self.projection

            lm.layers[ix].register_forward_hook(hook)

    def __call__(self, ids):
        if not safe(ids).all():
            raise ValueError("Excluded trajectory")
        self.cache.clear()
        n = ids.size(1) - M
        hidden = self.lm(input_ids=ids[:, :-1], use_cache=False).last_hidden_state
        return hidden[:, n - 1 :], torch.stack([self.cache[k] for k in TAPS], 1)

    def sample(self, h, g):
        out = []
        for rows in h.flatten(0, 1).split(256):
            logits = rows @ self.lm.embed_tokens.weight.T
            probs = logits.float().softmax(-1)
            out.append(torch.multinomial(probs, 1, generator=g))
        return torch.cat(out).view(len(h), M)


def check(reader, index):
    ids, lens, _ = load_published(ROOT / "posted/wc_0055.pt")
    prompts, n = ids[:64].cuda(), ids.size(1) - M
    g = generator(43728)
    a, ta = reader(prompts)
    edited = prompts.clone()
    edited[:, n + 7 :] = 12
    b, tb = reader(edited)
    diff = (a[:, :8] - b[:, :8]).abs().max().item()
    gap = (ta[:, :, : n + 7] - tb[:, :, : n + 7]).abs().max().item()
    if max(diff, gap) > 0.002:
        raise ValueError(f"causal discrepancy {diff} {gap}")
    h = reader.lm(input_ids=prompts[:4, :n], use_cache=False).last_hidden_state[:, -1]
    p = (a[:4, 0] @ reader.lm.embed_tokens.weight.T).float().log_softmax(-1)
    q = (h @ reader.lm.embed_tokens.weight.T).float().log_softmax(-1)
    replay = float((p.exp() * (p - q)).sum(1).mean())
    if replay > 0.02:
        raise ValueError("Very different first prediction")
    first = ids[:, n].cuda()
    empirical = float(-p[0, first].mean())
    expected = float(-(p[0].exp() * p[0]).sum())
    print("first nll,entropy", empirical, expected, "replay KL", replay, flush=True)
    if abs(empirical - expected) > 0.2:
        raise ValueError("First prediction mismatch with archive")
    rate = []
    for bs in (32, 64, 128):
        x = ids[:bs].cuda()
        torch.cuda.synchronize()
        t = time.monotonic()
        for _ in range(3):
            u, state = reader(x)
            y = reader.sample(u, g)
            assert y.shape == (bs, M)
        torch.cuda.synchronize()
        rate.append(
            dict(
                batch=bs,
                rows_per_second=3 * bs / (time.monotonic() - t),
                gb=torch.cuda.max_memory_allocated() / 1.0e9,
            )
        )
    pile, _, info = corpus(index, 64, 84)
    assert safe(pile).all()
    return dict(
        first_nll=empirical,
        first_entropy=expected,
        replay_kl=replay,
        max_state_causality=diff,
        max_tape_causality=gap,
        throughput=rate,
        pile=info,
    )


def prepare(out, config, reader, index, commit):
    num = config.get("train", 2048)
    dev = config.get("dev", 512)
    count = num + dev
    batch = config.get("batch", 64)
    assert count < 4096 and count % batch == 0
    banks = sorted((ROOT / "posted").glob("wc_*.pt"))
    assert len(banks) == 20
    pile, keys, info = corpus(index, count * len(banks), 84)
    save_pt(out / "document_ids.pt", torch.tensor(keys))
    save_json(out / "pile.json", info)
    timings = time.monotonic()
    result = {}
    for i, file in enumerate(banks):
        ids, observed, published_ids = load_published(file)
        n = ids.size(1) - M
        prompt = ids[0, :n]
        unrelated = pile[i * count : (i + 1) * count, : n + M]
        spliced = torch.cat((prompt[None].expand(count, -1), unrelated[:, n:]), 1)
        report = dict(n=n, train=num, dev=dev, files={})
        for arm, values in [
            ("on", ids[:count]),
            ("splice", spliced),
            ("pile", unrelated),
        ]:
            if not safe(values).all():
                raise ValueError("Excluded pair in full trajectory")
            g = generator(1811709 + i * 128)
            length = (
                observed[:count]
                if arm == "on"
                else torch.full((count,), M, dtype=torch.long)
            )
            tensor, labels = [], []
            for chunk in values.split(batch):
                h, states = reader(chunk.cuda())
                sampled = reader.sample(h, g)
                tensor.append(states.cpu())
                labels.append(sampled.cpu())
            y = torch.cat(labels)
            # If a replacement label completes the excluded pair, remove the
            # offending prefix before it can be used to train or validate.
            valid = torch.arange(M)[None] < length[:, None]
            banned = (values[:, n - 1 : -1] == PAIR[0]) & (y == PAIR[1])
            removed = int((valid & banned).sum())
            valid &= ~banned
            path = out / f"{file.stem}-{arm}.pt"
            save_pt(
                path,
                dict(
                    tokens=values.int().clone(),
                    valid=valid,
                    tape=torch.cat(tensor),
                    labels=y.int(),
                ),
            )
            report["files"][arm] = dict(
                sha256=sha(path), removed=removed, positions=int(valid.sum())
            )
        test = out / (file.stem + "-test.pt")
        save_pt(
            test,
            dict(
                tokens=ids[count:].int(),
                length=observed[count:].clone(),
                row_ids=published_ids[count:].clone(),
            ),
        )
        report["files"]["test"] = dict(sha256=sha(test), rows=len(ids) - count)
        result[file.stem] = report
        save_json(out / "data.json", result)
        print(
            "Qwen prepared",
            file.stem,
            n,
            round(time.monotonic() - timings, 1),
            flush=True,
        )
        if i % 4 == 3:
            commit()
    return dict(info=info, banks=result, train=num, dev=dev)


@torch.inference_mode()
def run(stage, out, config, commit):
    index = load_index()
    print("loaded index", len(index["train"]), len(index["paths"]), flush=True)
    reader = Reader(subject())
    print("loaded native BF16 Qwen", flush=True)
    result = (
        check(reader, index)
        if stage == "qcheck"
        else prepare(out, config, reader, index, commit)
    )
    save_json(out / "summary.json", result)
    return result
