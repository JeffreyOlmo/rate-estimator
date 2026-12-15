"""Replay the first shared-prompt update on CPU without the packed training cache."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch

from .audit import require
from .model import Config, masks
from .multiprompt import PromptEstimator, checked_material, corpus
from .prepare import run_layers


def schedule(cfg, settings, through):
    """Recreate shuffled prompt cycles and count exact forward scoring masks."""
    seed = settings["seed"]
    groups = list(range(len(settings["prompts"])))
    generators = [torch.Generator().manual_seed(seed + 10 * i + 2) for i in groups]
    picker = random.Random(seed + 100)
    hits = Counter()
    for t in range(through):
        j = t % len(groups)
        if not j:
            picker.shuffle(groups)
        i = groups[j]
        mask = masks(cfg, settings["batch"], generators[i], mode=settings["mode"])
        if not t:
            first = (i, mask)
        x, y = mask.split([cfg.inputs, cfg.outputs], dim=1)
        exact = x.all(1) & y.any(1) & (y[:, 1:] >= y[:, :-1]).all(1)
        hits.update((~y[exact]).sum(1).tolist())
    return first, dict(sorted(hits.items()))


def replay(folder, source):
    from transformers import Qwen3_5TextConfig
    from safetensors import safe_open

    info = json.loads((folder / "settings.json").read_text())
    s = info["settings"]
    prompts = s["prompts"]
    checked_material(source, prompts)
    log = [
        json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()
    ]
    require(log[0]["step"] == 1, "Expected first-step monitor")
    panel = json.loads((folder / "dashboard_rates.json").read_text())["dev"]
    qwen = source / "qwen"
    native = Qwen3_5TextConfig(
        **json.loads((qwen / "config.json").read_text())["text_config"]
    )
    native._attn_implementation = "sdpa"
    cfg = Config(
        info["meta"]["n"],
        info["meta"]["m"],
        native.vocab_size,
        native.hidden_size,
        len(native.layer_types),
        width=s["width"],
        depth=s["depth"],
        read_native=s["native"],
        mirror_native=s["mirror_native"],
        normalize_exchange=s.get("normalize_exchange", False),
    )
    torch.manual_seed(s["seed"])
    model = PromptEstimator(cfg, prompts)
    require(
        sum(p.numel() for p in model.parameters()) == s["parameters"],
        "Architecture mismatch",
    )
    (i, mask), hits = schedule(cfg, s, log[-1]["step"])
    model.active = i
    bank = corpus(source, prompts[i])
    train = bank["splits"]["train"][:, 1]
    disc = bank["splits"]["discovery"][:, 1]
    draw = torch.Generator().manual_seed(s["seed"] + 10 * i + 1)
    ids = bank["tokens"][
        train[torch.randint(len(train), (s["batch"],), generator=draw)]
    ]
    peers = disc[torch.randint(len(disc), (s["batch"], 2), generator=draw)]
    history = bank["tokens"][peers, : cfg.inputs].flatten(1)

    # No row sharing, prompt-state reuse, or packed indexing. Deliberately
    # poison everything beyond the first hidden token in each row.
    lengths = mask.long().argmax(1)
    size = int(lengths.max())
    ix = lengths.nonzero().flatten()
    require(size > 0, "This first batch has no native inputs")
    prompt = torch.tensor(bank["meta"]["prompt"])
    full = torch.cat([prompt.expand(len(ix), -1), ids[ix, :size]], 1)
    tape = torch.zeros(
        len(ids), cfg.native_depth, size, cfg.native_width, dtype=torch.float16
    )

    def capture(t, h):
        tape[ix, t] = h[:, len(prompt) :].half()

    with safe_open(
        qwen / "model.safetensors-00001-of-00001.safetensors",
        framework="pt",
        device="cpu",
    ) as weights:
        run_layers(native, weights, full, 8, capture, common=0)
    tape.masked_fill_(
        torch.arange(size)[None, None, :, None] >= lengths[:, None, None, None],
        torch.nan,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"] / max(1, s["warmup"]))
    loss = model.loss(ids, mask, tape, history)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    require(
        model.offsets.grad.norm(dim=1).nonzero().flatten().tolist() == [i],
        "Wrong prompt gradient",
    )
    active = {
        name: sum(
            all(
                w.grad is not None and w.grad.count_nonzero().item()
                for w in block.native.parameters()
            )
            for block in stack.blocks
        )
        for name, stack in (("forward", model.fwd), ("backward", model.bwd))
    }
    opt.step()
    model.eval()
    errors = []
    for index, pid in enumerate(prompts):
        model.active = index
        scores = {
            tuple(e): lp
            for (e, _, _, p, _), lp in zip(
                panel["events"], panel["scores"]["1"], strict=True
            )
            if p == pid
        }
        paths = [e for e in scores if len(e) == 3]
        sample = paths[:: max(1, len(paths) // 5)][:5]
        actual = model.log_rates(torch.tensor(sample))
        expected = torch.tensor(
            [[scores[e[:k]] for k in (1, 2, 3)] for e in sample], dtype=torch.double
        )
        errors.append((actual - expected).abs())
    delta = torch.cat(errors)
    result = dict(
        first_prompt=prompts[i],
        loss=loss.item(),
        gradient_norm=norm.item(),
        loss_error=abs(loss.item() - log[0]["train_nats"]),
        norm_error=abs(norm.item() - log[0]["max_grad_norm"]),
        native_layers_with_gradients=active,
        dev_scores=delta.numel(),
        max_log_error=delta.max().item(),
        mask_steps=log[-1]["step"],
        forward_masks_by_prefix_length=hits,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    require(
        max(result["loss_error"], result["norm_error"], result["max_log_error"]) < 5e-5,
        "First update differs from the published run",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    replay(args.folder, args.source)
