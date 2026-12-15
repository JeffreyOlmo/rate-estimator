"""Fifty recorded temperature-one response tokens. Deterministic train-only replay plan."""

import argparse
import json
from pathlib import Path

import torch

from .model import DEFAULT_MASK_MODE, MASK_MODES, Config, masks
from .prepare import (
    BANK,
    SPLITS,
    bank_digest,
    check_bank,
    native_rows,
    run_layers,
    verify,
)


def exposures(bank, steps, batch, seed, mode=DEFAULT_MASK_MODE, *, resume=None):
    """Largest visible prefix needed for each row. Reproduce fit's two sampling streams."""
    tr = bank["splits"]["train"][:, 1]
    disc = bank["splits"]["discovery"]
    a = torch.Generator().manual_seed(seed + 1)
    b = torch.Generator().manual_seed(seed + 2)
    if resume is not None:
        a.set_state(resume["draw"])
        b.set_state(resume["masks"])
        steps -= resume["step"]
        if steps <= 0:
            raise ValueError("No remaining steps in replay")
    meta = bank["meta"]
    cfg = Config(meta["n"], meta["m"], meta["vocab"], 1024, 24)
    lengths = torch.zeros(len(bank["tokens"]), dtype=torch.long)
    for _ in range(steps):
        key = tr[torch.randint(len(tr), (batch,), generator=a)]
        torch.randint(len(disc), (batch, 2), generator=a)
        mask = masks(cfg, batch, b, mode=mode)
        prefix = mask.long().argmax(1)
        lengths.scatter_reduce_(0, key, prefix, reduce="amax")
    return lengths


def build(source, pilot, out):
    base = torch.load(pilot, weights_only=True, mmap=True, map_location="cpu")
    old = base["meta"]
    if (
        old["n"] != 2
        or old["m"] != 3
        or old["digests"] != verify(source, old["prompt_id"])
    ):
        raise ValueError("Different native source or model")
    data = torch.load(
        source / BANK / (old["prompt_id"] + ".pt"),
        weights_only=True,
        map_location="cpu",
    )
    if any(len(r) > 50 for r in data["responses"]):
        raise ValueError("Unexpected longer response")
    rows = list(native_rows(data, 50, old["seed"]))
    tokens = torch.tensor([row for _, _, row in rows])
    splits, mapping = {}, torch.empty(len(tokens), dtype=torch.long)
    for name in SPLITS:
        old_rows = dict(base["splits"][name].tolist())
        pairs = [(rid, i) for i, (rid, split, _) in enumerate(rows) if split == name]
        splits[name] = torch.tensor(pairs)
        for rid, i in pairs:
            mapping[i] = old_rows[rid]
    if not torch.equal(tokens[:, :2], base["tokens"][mapping, :2]):
        raise ValueError("Pilot input prefix does not match native data")
    # Only the first two states are common between the two tasks.
    prefix = base["tape"][:, :, :2].clone()
    meta = dict(
        old,
        m=48,
        task="sampled50",
        native_retained=len(tokens),
        counts={k: len(v) for k, v in splits.items()},
    )
    bank = dict(
        tokens=tokens, splits=splits, meta=meta, tape=prefix, prefix_index=mapping
    )
    out.mkdir(parents=True, exist_ok=False)
    with (out / "bank.pt").open("xb") as f:
        torch.save(bank, f)
    print(meta["counts"], flush=True)
    return bank


def canonicalize_prefixes(tokens, offsets, packed):
    """Use one stored post-block vector per distinct visible training prefix.

    Different replay lengths can change rounding in the causal decoder. The
    representative is the first training row with that prefix, independent
    of its suffix. Only call this on a newly constructed, writable cache.
    """
    first = {}
    for row, (start, limit) in enumerate(offsets.tolist()):
        if limit <= 2:
            continue
        ids = tokens[row, :limit].tolist()
        for j in range(2, limit):
            dest = start + j - 2
            source = first.setdefault(tuple(ids[: j + 1]), dest)
            if source != dest:
                packed[:, dest].copy_(packed[:, source])


def prefix_representatives(tokens, lengths):
    """A row with a longer visible prefix can supply all its shorter prefixes."""
    owners, representatives = {}, {}
    for row in torch.argsort(lengths, descending=True, stable=True).tolist():
        limit = int(lengths[row])
        if limit <= 2:
            break
        key = tuple(tokens[row, :limit].tolist())
        if key not in owners:
            for size in range(3, limit + 1):
                owners.setdefault(key[:size], row)
        representatives[row] = owners[key]
    return representatives


@torch.inference_mode()
def replay(
    bank, source, out, steps, batch, seed, modes=(DEFAULT_MASK_MODE,), device="cpu",
    *, resume=None,
):
    lengths = torch.stack(
        [exposures(bank, steps, batch, seed, mode, resume=resume) for mode in modes]
    ).amax(0)
    representatives = prefix_representatives(bank["tokens"], lengths)
    keys = torch.tensor(sorted(set(representatives.values())), dtype=torch.long)
    needed = lengths[keys]
    print(
        "Native replay rows",
        len(keys),
        "variable positions",
        int(needed.sum()),
        flush=True,
    )
    from safetensors import safe_open
    from transformers import Qwen3_5TextConfig

    directory = source / "qwen"
    cfg = Qwen3_5TextConfig(
        **json.loads((directory / "config.json").read_text())["text_config"]
    )
    cfg._attn_implementation = "sdpa"
    prompt = torch.tensor(bank["meta"]["prompt"])
    start = len(prompt)
    (shard,) = set(
        json.loads((directory / "model.safetensors.index.json").read_text())[
            "weight_map"
        ].values()
    )
    # Per-row pointers into packed residuals. Never materialize a dense 4,018 x 24 x 50 x 1024 array.
    offsets = torch.zeros(len(bank["tokens"]), 2, dtype=torch.long)
    offset = 0
    groups = []
    for lo, hi in ((2, 10), (10, 22), (22, 35), (35, 49)):
        rows = keys[(needed > lo) & (needed <= hi)]
        if len(rows):
            groups.append((rows, hi))
            offsets[rows, 0] = offset + torch.arange(len(rows)) * (hi - 2)
            offsets[rows, 1] = hi
            offset += len(rows) * (hi - 2)
    # Alias only through the requested prefix, never its representative's suffix.
    for row, owner in representatives.items():
        offsets[row, 0] = offsets[owner, 0]
        offsets[row, 1] = lengths[row]
    raw = out / "residuals.f16"
    with raw.open("xb") as f:
        f.truncate(2 * offset * len(cfg.layer_types) * cfg.hidden_size)
    packed = torch.from_file(
        str(raw),
        shared=True,
        dtype=torch.float16,
        size=offset * len(cfg.layer_types) * cfg.hidden_size,
    ).view(len(cfg.layer_types), offset, cfg.hidden_size)
    with safe_open(directory / shard, framework="pt", device="cpu") as weights:
        for rows, hi in groups:
            x = bank["tokens"][rows, :hi]
            ids = torch.cat((prompt.expand(len(x), -1), x), dim=1)
            p = int(offsets[rows[0], 0])

            def save(i, h):
                state = h[:, start + 2 :].half()
                if not torch.isfinite(state).all():
                    raise ArithmeticError("Nonfinite state")
                packed[i, p : p + len(x) * (hi - 2)].view_as(state).copy_(state)

            print("Replaying", len(x), "prefixes through", hi, flush=True)
            run_layers(
                cfg,
                weights,
                ids.to(device),
                8 if device == "cpu" else 128,
                save,
                common=start,
            )
    canonicalize_prefixes(bank["tokens"], offsets, packed)
    with (out / "index.pt").open("xb") as f:
        torch.save(
            dict(
                offsets=offsets,
                positions=offset,
                canonical_prefixes=True,
                bank_digest=bank_digest(bank),
                modes=list(modes),
                replay_device=device,
                after_step=0 if resume is None else resume["step"],
                steps=steps,
                batch=batch,
                seed=seed,
                meta=bank["meta"],
            ),
            f,
        )
    print("Replay ready", offset, "positions", flush=True)


def attach(bank, folder, mode=None, steps=None, batch=None, seed=None):
    info = torch.load(folder / "index.pt", weights_only=True, map_location="cpu")
    check_bank(bank, info)
    if mode is not None and (
        mode not in info.get("modes", ["mixed"])
        or steps > info["steps"]
        or batch != info["batch"]
        or seed != info["seed"]
    ):
        raise ValueError(
            f"Prepare a new sampled50 replay with --modes {mode} --steps {steps} --batch {batch} --seed {seed} before training"
        )
    _, d, _, w = bank["tape"].shape
    count = info["positions"]
    offsets = info["offsets"]
    raw = folder / "residuals.f16"
    if (
        offsets.shape != (len(bank["tokens"]), 2)
        or offsets.dtype != torch.long
        or raw.stat().st_size != 2 * count * d * w
    ):
        raise ValueError("Invalid replay index or file size")
    train = set(bank["splits"]["train"][:, 1].tolist())
    owners = {}
    for row, (start, end) in enumerate(offsets.tolist()):
        if start == end == 0:
            continue
        if (
            row not in train
            or not (2 < end < bank["tokens"].size(1))
            or not (0 <= start <= count - (end - 2))
        ):
            raise ValueError("Replay outside the training split or packed storage")
        # Aliases may share only positions with identical causal prefixes.
        ids = tuple(bank["tokens"][row, :end].tolist())
        for j in range(2, end):
            if owners.setdefault(start + j - 2, ids[: j + 1]) != ids[: j + 1]:
                raise ValueError("Aliased replay positions have different prefixes")
    packed = torch.from_file(str(raw), size=count * d * w, dtype=torch.float16).view(
        d, count, w
    )
    bank.update(offsets=offsets, residuals=packed)
    return bank


def gather(bank, key, hidden):
    size = int(hidden.long().argmax(1).max())
    if size == 0:
        return None
    native = bank["tape"][bank["prefix_index"][key]]
    if size <= 2:
        return native[:, :, :size]
    out = native.new_zeros((len(key), native.size(1), size, native.size(3)))
    out[:, :, :2] = native
    for i, (k, length) in enumerate(
        zip(key.tolist(), hidden.long().argmax(1).tolist(), strict=True)
    ):
        if length > 2:
            p, limit = bank["offsets"][k].tolist()
            if length > limit:
                raise ValueError(
                    "No native replay for this mask. Rebuild for these sampler settings."
                )
            out[i, :, 2:length] = bank["residuals"][:, p : p + length - 2]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=6157)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=[m for m in MASK_MODES if m != "scoring"],
        default=[DEFAULT_MASK_MODE],
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    bank = build(args.source, args.pilot, args.out)
    replay(bank, args.source, args.out, args.steps, args.batch, args.seed, args.modes)
