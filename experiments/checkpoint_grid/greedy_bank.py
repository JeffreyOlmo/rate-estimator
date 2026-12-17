"""Replay Qwen to collect greedy paths only. No query activation features."""

import json
import time
import torch
from torch.nn import functional as F

from experiments.rare_arc.qwen import native
from .qwen_grid import SEED, Tower, load_frame, tower
from .qwen_long import GAIN, LongRun, enable_fast_path

SOURCES = [f"checkpoint_grid_qwen_gain_{s}_1216a" for s in (1024, 2048)]
K = 1024


@torch.no_grad()
def greedy(lm, head, prompts):
    ids = prompts
    for _ in range(5):
        h = lm(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        nxt = F.linear(h, head).argmax(-1, keepdim=True)
        ids = torch.cat((ids, nxt), dim=1)
    return ids


def retain(paths, count):
    # One shared prompt law. A violation anywhere at any step excludes that
    # prompt everywhere, before the estimator sees any counts or sequences.
    ok = native.safe(paths).all(0)
    use = ok.nonzero().flatten()[:count]
    if len(use) != count:
        raise ValueError("Insufficient valid prompts")
    return paths[:, use], (~ok).sum().item()


@torch.no_grad()
def build(out, commit):
    t0 = time.monotonic()
    out.mkdir(exist_ok=False)
    torch.manual_seed(SEED)
    c = Tower(random_init=True, gain=GAIN, lr=0.0003)
    sources = [out.parent / name for name in SOURCES]
    records = [
        torch.load(path / "history.pt", weights_only=True, map_location="cpu")
        for path in sources
    ]
    assert torch.equal(records[0]["projection"], records[1]["projection"])
    proj = records[0]["projection"].cuda()
    cfg = dict(
        sources=SOURCES,
        steps=list(range(0, 2049, 8)),
        query_activations=False,
        prompt_length=8,
        contexts=K,
        draws=5,
        seed=SEED,
    )
    native.write(out / "config.json", cfg)
    verified = []
    paths = []

    def report(index, stage):
        r = dict(
            index=index,
            stage=stage,
            verified=verified,
            seconds=round(time.monotonic() - t0, 1),
        )
        native.write(out / "progress.json", r)
        print(r, flush=True)
        commit()

    report(0, "Loading fixed trajectory")
    lm = tower(True)
    enable_fast_path(lm)
    head = load_frame(native.SOURCE).cuda() * GAIN
    for j, source in enumerate(sources):
        plan = LongRun(1024, parent=sources[0] if j else None)
        text = plan.prepare(lm, head, c, SEED, out)
        assert torch.equal(text[1:].cpu(), records[j]["text"][1:])
        if not j:
            pool = plan.dev[128:, :32].reshape(-1, 8)
            g = torch.Generator().manual_seed(SEED + 123)
            prompts = pool[torch.randperm(len(pool), generator=g)[:1088]]
            assert native.safe(prompts).all()
        old = json.loads((source / "subject_metrics.json").read_text())
        for k in range(j, 129):
            if k:
                plan.advance(lm, head, k, proj)
            idx = k + 128 * j
            if (
                k
                and abs(plan.records[-1]["ce"] - old["records"][idx * 8 - 1]["ce"])
                > 1e-5
            ):
                raise ArithmeticError(f"Replay mismatch at {idx*8}")
            if k == 128:
                stored = torch.load(
                    source / "qwen_final.pt",
                    weights_only=True,
                    map_location="cpu",
                )
                for name, x in lm.state_dict().items():
                    if not torch.equal(x, stored["model"][name].cuda()):
                        raise ArithmeticError(f"Different endpoint {name}")
                del stored
                verified.append(idx * 8)
            paths.append(greedy(lm, head, prompts).cpu())
            if idx % 8 == 0 or idx == 1:
                report(idx + 1, "Generating greedy continuations")
        del plan
    kept, excluded = retain(torch.stack(paths), K)
    assert torch.equal(kept[:, :, :8], kept[:1, :, :8].expand(len(paths), -1, -1))
    y = kept[:, :, 8:].clone()
    native.save(out / "winners.pt", y)
    native.save(out / "teacher_prompts.pt", kept[0, :, :8].clone())
    cfg.update(
        excluded=excluded,
        distinct_prompts=len(kept[0, :, :8].unique(dim=0)),
        distinct=[len(a.unique(dim=0)) for a in y],
    )
    native.write(out / "config.json", cfg)
    report(257, "Verified")
    return verified
