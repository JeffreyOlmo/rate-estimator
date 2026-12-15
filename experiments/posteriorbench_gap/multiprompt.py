"""Joint PosteriorBench fit. One learned law vector per prompt, shared stacks and head."""

import json

import torch
from torch import nn

from .material import verify_file
from .fixed_masks import interleave, make_plan, next_batch
from .model import Config, Estimator, backward_and_clip, masks
from .prepare import BANK, DIGESTS, REVISION, SPLITS, native_rows, run_layers
from .sampled import exposures
from .sampled_eval import validation_panel, live_panel, record_extended

BATCH = 24
SEED = 6157
LR = 0.00015
ENGINES = ("dense", "packed", "graph", "graph-bf16")


class PromptEstimator(Estimator):
    """A batch belongs to one fixed prompt, including both of its discovery draws."""

    def __init__(self, cfg, prompts):
        super().__init__(cfg)
        self.prompts = tuple(prompts)
        if not self.prompts or len(set(self.prompts)) != len(self.prompts):
            raise ValueError("Expected distinct prompt IDs")
        self.active = 0
        self.offsets = nn.Parameter(torch.empty(len(prompts), cfg.width))
        nn.init.normal_(self.offsets, std=0.2)

    def law_vector(self):
        if isinstance(self.active, torch.Tensor):
            # A graph reads a new prompt index from this buffer on each replay.
            return self.law + self.offsets.index_select(0, self.active)[0]
        return self.law + self.offsets[self.active]

    @classmethod
    def from_snapshot(cls, saved, prompt, device="cpu"):
        if tuple(saved.get("settings", {}).get("prompts", saved["prompts"])) != tuple(
            saved["prompts"]
        ):
            raise ValueError("Checkpoint prompt order differs from training")
        if "files" in saved:
            # Avoid allocating a second 3.28 GB copy when using mapped release shards.
            with torch.device("meta"):
                model = cls(Config.from_checkpoint(saved["config"]), saved["prompts"])
            model.load_state_dict(saved["weights"], assign=True)
        else:
            model = cls(Config.from_checkpoint(saved["config"]), saved["prompts"])
            model.load_state_dict(saved["weights"])
        model.active = model.prompts.index(prompt)
        return model.to(device).eval()


def checked_material(source, prompts):
    expected = json.loads(DIGESTS.read_text())
    required = ["qwen/config.json", "qwen/model.safetensors.index.json",
                "qwen/model.safetensors-00001-of-00001.safetensors"]
    required.extend(f"{BANK}/{pid}.pt" for pid in prompts)
    return {name: verify_file(source / name, name, expected) for name in required}


def corpus(source, pid):
    src = torch.load(source / BANK / (pid + ".pt"), map_location="cpu", weights_only=True)
    if len(src["row_ids"]) != 4096 or len(set(map(int, src["row_ids"]))) != 4096:
        raise ValueError(f"Invalid IDs in {pid}")
    if any(len(r) > 50 for r in src["responses"]):
        raise ValueError("Unexpected response horizon")
    # Assign each source row before filtering its entire prompt and response.
    rows = list(native_rows(src, 50, 208110))
    tokens = torch.tensor([r for _, _, r in rows])
    parts = {s:torch.tensor([(rid, j) for j, (rid, label, _) in enumerate(rows) if label == s])
             for s in SPLITS}
    meta = dict(task="sampled50", n=2, m=48, prompt_id=pid, prompt=list(map(int, src["prompt"])),
                revision=REVISION, seed=208110, raw=4096, native_retained=len(rows),
                counts={s:len(rows) for s, rows in parts.items()})
    return dict(tokens=tokens, splits=parts, meta=meta)

@torch.no_grad()
def prepare_cache(bank, steps, seed, source):
    """Exactly one canonical post-block activation per needed training prefix."""
    from safetensors import safe_open
    from transformers import Qwen3_5TextConfig

    directory = source / "qwen"
    cfg = Qwen3_5TextConfig(**json.loads((directory / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "sdpa"
    bank["meta"]["vocab"] = cfg.vocab_size
    plan = bank.get("mask_plan")
    if plan is None:
        lengths = exposures(bank, steps, BATCH, seed)
    else:
        lengths = plan["limits"]
        if len(plan["index"]) != steps * bank["batch_size"]:
            raise ValueError("Training schedule differs from activation replay")
    available = torch.zeros(len(lengths), dtype=torch.bool)
    available[bank["splits"]["train"][:, 1]] = True
    assert not lengths[~available].any()
    # Process longest prefixes first. When a shorter prefix repeats, its
    # causal state is already stored, independent of any following tokens.
    owners = {}
    mapping = torch.zeros(len(lengths), 49, dtype=torch.long)
    rows, srcpos = [], []
    for row in lengths.argsort(descending=True, stable=True).tolist():
        n = int(lengths[row])
        if n == 0:
            break
        key = tuple(bank["tokens"][row, :n].tolist())
        if key not in owners:
            for j in range(n):
                k = key[:j+1]
                if k not in owners:
                    srcpos.append(len(rows) * 49 + j)
                    owners[k] = len(owners) + 1
            rows.append(row)
        mapping[row, :n] = torch.tensor([owners[key[:j+1]] for j in range(n)])
    # Index 0 is a true zero vector for masked positions.
    prompt = torch.tensor(bank["meta"]["prompt"])
    ids = torch.cat((prompt.expand(len(rows), -1), bank["tokens"][rows, :49]), 1).cuda()
    tape = torch.zeros((len(owners) + 1, len(cfg.layer_types), cfg.hidden_size),
                       dtype=torch.float16, device="cuda")
    pos = torch.tensor(srcpos, device="cuda")
    ix, jx = pos // 49, pos % 49 + len(prompt)
    def save(i, h):
        tape[1:, i].copy_(h[ix, jx])
    shard = directory / "model.safetensors-00001-of-00001.safetensors"
    with safe_open(shard, framework="pt", device="cpu") as weights:
        run_layers(cfg, weights, ids, 128, save, common=len(prompt))
    if not all(torch.isfinite(part).all() for part in tape.split(4096)) or not (mapping.ne(0).sum(1) == lengths).all():
        raise RuntimeError("Incomplete or nonfinite native replay")
    bank.update(lookup=mapping, cache=tape.cpu(),
                draw=torch.Generator().manual_seed(seed+1),
                rng=torch.Generator().manual_seed(seed+2))
    return dict(prompt=bank["meta"]["prompt_id"], rows=len(rows), states=len(owners),
                mask_budget=plan["audit"] if plan is not None else None,
                mb=round(tape.nbytes/1e6), counts=bank["meta"]["counts"])


def make_backward(model, engine):
    """Build once per run. Graph replay owns its gradient buffers between updates."""
    if engine not in ENGINES:
        raise ValueError(f"Unknown training engine {engine}")
    if engine.startswith("graph"):
        from .training_speed import GraphStep

        return GraphStep(model, bf16=engine == "graph-bf16").backward

    def eager(*data):
        model.zero_grad(set_to_none=True)
        return backward_and_clip(model, *data)

    return eager


def sample(bank, cfg, engine="dense", device="cuda"):
    train = bank["splits"]["train"][:, 1]
    disc = bank["splits"]["discovery"][:, 1]
    if "mask_plan" in bank:
        idx, mask = next_batch(bank["mask_plan"], bank["batch_size"])
    else:
        idx = train[torch.randint(len(train), (BATCH,), generator=bank["draw"])]
        mask = masks(cfg, BATCH, bank["rng"], mode="permutation")
    peer = disc[torch.randint(len(disc), (len(idx), 2), generator=bank["draw"])]
    tape = None
    if engine != "dense":
        from .training_speed import packed_cache

        tape = packed_cache(bank, idx, mask, device, static=engine.startswith("graph"))
    elif length := int(mask.long().argmax(1).max()):
        required = mask[:, :length].cumsum(1) == 0
        loc = bank["lookup"][idx, :length].masked_fill(~required, 0)
        if (loc[required] == 0).any():
            raise ValueError("Missing planned training prefix")
        tape = bank["cache"][loc].permute(0, 2, 1, 3).contiguous().to(device)
    return (
        bank["tokens"][idx].to(device, non_blocking=True),
        mask.to(device, non_blocking=True),
        tape,
        bank["tokens"][peer, : cfg.inputs].flatten(1).to(device, non_blocking=True),
    )


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",",":")))
    tmp.replace(path)


def check_prompt_order(model, banks):
    if tuple(b["meta"]["prompt_id"] for b in banks) != model.prompts:
        raise ValueError("Bank order differs from the model's prompt order")


@torch.no_grad()
def monitor(model, banks):
    """Independent denominators for each prompt, one equally weighted dev score."""
    by_prompt, points = {}, {"dev": [], "test": []}
    check_prompt_order(model, banks)
    active, training = model.active, model.training
    try:
        model.eval()
        for i, b in enumerate(banks):
            model.active = i
            pid = model.prompts[i]
            rows = b["tokens"][b["splits"]["dev"][:, 1]]
            by_prompt[pid] = validation_panel(model, rows, batch=256)
            for split in points:
                summary, values = live_panel(model, b, split, through=6)
                points[split].append((pid, summary, [round(v, 6) for v in values]))
    finally:
        model.active = active
        model.train(training)
    return by_prompt, points


def package_rates(rates, step, best, points):
    for split, panels in points.items():
        events, values, lengths = [], [], {}
        extra_events, extra_values = [], []
        for pid, summary, scores in panels:
            if pid in lengths or len(scores) != len(summary["events"]):
                raise ValueError("Duplicate prompt or mismatched prompt scores")
            lengths[pid] = summary["draws"]
            events.extend([*e, pid, summary["draws"]] for e in summary["events"])
            values.extend(scores)
            if extra := summary.get("extended"):
                if len(extra["events"]) != len(extra["values"]):
                    raise ValueError("Mismatched extended prompt scores")
                extra_events.extend([*e, pid, summary["draws"]] for e in extra["events"])
                extra_values.extend(extra["values"])
        if split not in rates:
            rates[split] = dict(
                events=events, draws=sum(lengths.values()), lengths=lengths, scores={}
            )
        if events != rates[split]["events"] or len(values) != len(events):
            raise ValueError("Event panel changed during training")
        rates[split]["scores"][str(step)] = values
        record_extended(rates[split], step, extra_events, extra_values)
    rates.update(best=best, snapshots=True)


def plan_block(banks, previous, batch_size=64):
    """Regenerate exactly on retry. Start a fresh plan after all visits."""

    stride = sum(len(b["splits"]["train"]) for b in banks)
    block, offset = divmod(previous, stride)
    seed = SEED + block * 1_000_000
    for i, b in enumerate(banks):
        b["batch_size"] = batch_size
        b["mask_plan"] = make_plan(b, seed + 10*i, batch_size)
    order = interleave([b["mask_plan"] for b in banks], batch_size, seed + 100)
    for i in order[:offset]:
        banks[i]["mask_plan"]["cursor"] += batch_size
    return order, offset, seed
