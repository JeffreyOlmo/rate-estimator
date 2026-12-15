"""Joint PosteriorBench fit. One learned law vector per prompt, shared stacks and head."""

import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn

from .material import verify_file
from .fixed_masks import interleave, make_plan, next_batch
from .model import Config, Estimator, backward_and_clip, masks
from .prepare import BANK, DIGESTS, REVISION, SPLITS, native_rows, run_layers
from .sampled import exposures
from .sampled_eval import validation_panel, live_panel, direct, joint_factors, record_extended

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


@torch.no_grad()
def evaluate(model, banks, root, best):
    snapshot = torch.load(root / "best.pt", weights_only=True, map_location="cpu")
    check_prompt_order(model, banks)
    if snapshot["step"] != best or tuple(snapshot["prompts"]) != model.prompts:
        raise ValueError("Wrong checkpoint or prompt order")
    model.load_state_dict(snapshot["weights"])
    model.eval()
    outputs = {}
    for i, b in enumerate(banks):
        model.active = i
        pid = model.prompts[i]
        split = b["splits"]["test"]
        rows = b["tokens"][split[:, 1]]
        y = direct(model, rows[:, 2:], batch=256)
        x = torch.cat([joint_factors(model, block.cuda()).cpu() for block in rows.split(256)])
        joint = y[:, -1] + x.sum(1)
        if not joint.isfinite().all():
            raise ArithmeticError("Nonfinite held-out log score")
        atomic(root / (pid + "-paths.pt"), dict(row_ids=split[:, 0], output_log_rates=y,
                                               input_log_conditionals=x, log_joint=joint))
        outputs[pid] = dict(test_draws=len(rows), joint=float(-joint.mean()/50),
                            continuation=float(-y[:, -1].mean()/48),
                            curve=(-y.mean(0) / torch.arange(1, 49)).tolist())
        print("Evaluated", pid, outputs[pid]["joint"], flush=True)
    def mean(key):
        return sum(o[key] for o in outputs.values()) / len(outputs)
    return dict(checkpoint_step=best, by_prompt=outputs,
                test_draws=sum(o["test_draws"] for o in outputs.values()),
                joint_response_nats_per_token=mean("joint"),
                continuation_nats_per_token=mean("continuation"),
                depths={str(k+1):{"output_nats_per_token":sum(o["curve"][k] for o in outputs.values())/len(outputs)}
                        for k in range(48)})


def run(prompts, steps, root, commit, masks_per_record=None, engine="dense"):
    if engine not in ENGINES:
        raise ValueError("Unknown training engine")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    source = Path("/data")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    digests = checked_material(source, prompts)
    banks = [corpus(source, p) for p in prompts]
    batch_size = BATCH
    if masks_per_record is not None:
        if steps is not None or masks_per_record != 64:
            raise ValueError("The 64-mask schedule determines its own number of steps")
        batch_size = 64
        for i, b in enumerate(banks):
            b["batch_size"] = batch_size
            b["mask_plan"] = make_plan(b, SEED + 10*i, masks_per_record)
        order = interleave([b["mask_plan"] for b in banks], batch_size, SEED + 100)
        steps = len(order)
    else:
        groups = list(range(len(prompts)))
        order = []
        picker = random.Random(SEED + 100)
        while len(order) < steps:
            picker.shuffle(groups)
            order.extend(groups)
        order = order[:steps]
    counts = {s:sum(len(b["splits"][s]) for b in banks) for s in SPLITS}
    meta = dict(prompt_id=f"{len(prompts)} prompts", raw=4096*len(prompts),
                native_retained=sum(counts.values()), counts=counts, n=2, m=48)
    cfg = Config(2, 48, 248320, 1024, 24, width=64, depth=24, mirror_native=True)
    model = PromptEstimator(cfg, prompts).cuda()
    settings = dict(task="sampled50", mode="permutation", steps=steps, width=64, depth=24,
                    prompts=prompts, seed=SEED, batch=batch_size, lr=LR, warmup=128, interval=512,
                    masks_per_record=masks_per_record, total_examples=steps * batch_size,
                    mirror_native=True, native=True, dev_factors_per_row=2,
                    parameters=sum(p.numel() for p in model.parameters()))
    settings["engine"] = engine
    info = dict(meta=meta, settings=settings)
    atomic(root/"settings.json", info)
    if masks_per_record is not None:
        atomic(root/"mask_budget.json", {p:b["mask_plan"]["audit"] for p,b in zip(prompts,banks,strict=True)})
    atomic(root/"splits.pt", dict(digests=digests,
           assignments={p:b["splits"] for p,b in zip(prompts,banks,strict=True)}))
    commit()
    yield "setup", info
    audit = []
    for i, b in enumerate(banks):
        row = prepare_cache(b, order.count(i), SEED+10*i, source)
        if b["meta"]["vocab"] != cfg.vocab or b["cache"].shape[1:] != (24, 1024):
            raise ValueError("Different Qwen checkpoint")
        audit.append(row)
        print(row, flush=True)
        yield "prepared", row
    atomic(root/"audit.json",audit)
    torch.cuda.empty_cache()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, fused=True)
    backward = make_backward(model, engine)
    start = time.monotonic()
    best = float("inf")
    series, rates, losses, norms = [], {}, [], []
    for step,i in enumerate(order,1):
        model.active = i
        model.train()
        opt.param_groups[0]["lr"] = LR * min(step/128, 1.)
        loss, grad = backward(*sample(banks[i], cfg, engine))
        norms.append(grad.detach())
        losses.append(loss.detach())
        opt.step()
        if step not in (1,128,steps) and step % 512:
            continue
        dev, points = monitor(model, banks)
        nll = sum(dev.values()) / len(dev)
        log = dict(step=step, masked_examples=step*batch_size,
                   dev_output_nats=nll, dev_by_prompt=dev, lr=opt.param_groups[0]["lr"],
                   train_nats=float(torch.stack(losses).mean()),
                   max_grad_norm=float(torch.stack(norms).max()), seconds=round(time.monotonic()-start, 2))
        series.append(log)
        losses.clear()
        norms.clear()
        if not math.isfinite(nll):
            raise ArithmeticError("Nonfinite dev loss")
        snapshot = dict(**model.snapshot(), prompts=prompts, settings=settings, step=step)
        if nll < best:
            best, best_step = nll, step
            atomic(root/"best.pt",snapshot)
        atomic(root/"last.pt", dict(**snapshot, optimizer=opt.state_dict(), order=order,
                                  plan_cursors=[b.get("mask_plan", {}).get("cursor") for b in banks],
                                  samplers=[(b["draw"].get_state(), b["rng"].get_state()) for b in banks]))
        package_rates(rates, step, best_step, points)
        atomic(root/"dashboard_rates.json", rates)
        with (root/"history.jsonl").open("a") as f:
            f.write(json.dumps(log, allow_nan=False)+"\n")
        commit()
        print("Checkpoint",step,"dev",nll,"best",best_step,flush=True)
        if masks_per_record and step != 1:
            # Relay only the new scores. The full snapshot stays on the volume.
            yield "delta", log, best_step, {
                s: rates[s]["scores"][str(step)]
                + rates[s].get("extended", {}).get("scores", {}).get(str(step), [])
                for s in ("dev", "test")
            }
        else:
            yield "checkpoint", series, rates
    if masks_per_record:
        for b in banks:
            plan = b["mask_plan"]
            if plan["cursor"] != len(plan["index"]):
                raise RuntimeError("Training stopped short of the per-record mask budget")
    result = evaluate(model,banks,root,best_step)
    atomic(root/"metrics.json",result)
    commit()
    yield "complete", result
