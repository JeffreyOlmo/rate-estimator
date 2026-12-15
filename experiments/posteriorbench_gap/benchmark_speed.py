"""Single bounded A10G speed comparison. Only synthetic CPU data, no volumes."""

from pathlib import Path


def benchmark():
    import gc
    import json
    import time
    import traceback
    import torch
    from experiments.posteriorbench_gap.model import (
        Config,
        random_subset,
    )
    from experiments.posteriorbench_gap.multiprompt import (
        PromptEstimator,
        make_backward,
        sample,
    )

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(880)
    start = time.monotonic()
    cfg = Config(2, 48, 248320, 1024, 24)
    prompts = list(range(15))
    batch = 64
    warmup, steps = 8, 48
    total = (warmup + steps) * batch
    masks = random_subset(total, 50, torch.Generator().manual_seed(6161))
    lengths = masks.long().argmax(1)
    needed = torch.arange(49)[None, :] < lengths[:, None]
    slots = torch.zeros(total, 49, dtype=torch.long)
    slots[needed] = torch.arange(1, int(needed.sum()) + 1)
    cache = torch.randn(int(needed.sum()) + 1, 24, 1024, dtype=torch.float32).half()
    cache[0].zero_()
    tok = torch.randint(cfg.vocab, (total + 256, 50))
    prompt_ids = [(7 * i + 3) % 15 for i in range(steps + warmup)]

    reference = {}

    def trial(mode):
        torch.manual_seed(6157)
        model = PromptEstimator(cfg, prompts).cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=0.00015, fused=True)
        backward = make_backward(model, mode)
        train = torch.arange(total)
        disc = torch.arange(total, total + 256)
        bank = dict(
            tokens=tok,
            lookup=slots,
            cache=cache,
            mask_plan=dict(cursor=0, index=train, hidden=masks),
            batch_size=batch,
            splits=dict(
                train=torch.stack([train, train], 1),
                discovery=torch.stack([disc, disc], 1),
            ),
            draw=torch.Generator().manual_seed(997),
        )
        losses, norms, correct = [], [], []
        torch.cuda.reset_peak_memory_stats()
        for step, pid in enumerate(prompt_ids):
            if step == warmup:
                torch.cuda.synchronize()
                begin = time.monotonic()
            model.active = pid
            model.train()
            opt.param_groups[0]["lr"] = 0.00015 * (step + 1) / 128
            data = sample(bank, cfg, mode)
            loss, norm = backward(*data)
            if step < warmup:
                correct.append(model.offsets.grad.norm(dim=1).argmax())
            losses.append(loss.detach())
            norms.append(norm.detach())
            opt.step()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - begin
        assert torch.stack(correct).tolist() == prompt_ids[:warmup]
        assert torch.isfinite(torch.stack(losses)).all()
        trace = torch.stack(losses).cpu()
        reference.setdefault("loss", trace)
        return dict(
            ms=1000 * elapsed / steps,
            examples_per_second=steps * batch / elapsed,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            loss_first=float(losses[0]),
            norm_first=float(norms[0]),
            loss_last=float(losses[-1]),
            max_loss_delta=float((trace - reference["loss"]).abs().max()),
        )

    extent = lengths.view(-1, batch)[warmup:]
    result = dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        updates=steps,
        padded=float(extent.max(1).values.float().mean()) * batch,
        visible=float(extent.sum(1).float().mean()),
    )
    for mode in ("dense", "graph-bf16", "packed", "graph"):
        if time.monotonic() - start > 49:
            break
        gc.collect()
        torch.cuda.empty_cache()
        try:
            result[mode] = trial(mode)
        except Exception:
            result[mode] = traceback.format_exc()[-2000:]
        print(mode, json.dumps(result[mode]), flush=True)
    result["seconds"] = time.monotonic() - start
    return result


def main():
    import modal
    import json

    root = Path(__file__).resolve().parents[2]
    app = modal.App("posteriorbench-speed-check", include_source=False)
    image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "torch==2.8.0", "numpy==2.2.6"
    )
    files = [
        "experiments/__init__.py",
        "experiments/qwen_operator/__init__.py",
        "experiments/qwen_operator/panel.py",
    ]
    files.extend(
        "experiments/posteriorbench_gap/" + name + ".py"
        for name in (
            "__init__",
            "model",
            "sampled",
            "sampled_eval",
            "multiprompt",
            "prepare",
            "fixed_masks",
            "training_speed",
        )
    )
    for name in files:
        image = image.add_local_file(root / name, "/root/" + name)
    fn = app.function(
        image=image,
        serialized=True,
        gpu="A10G",
        cpu=6,
        memory=12288,
        timeout=72,
        max_containers=1,
        retries=0,
    )(benchmark)
    with modal.enable_output(), app.run():
        print(json.dumps(fn.remote(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
