"""Paired greedy and temperature-annealed generations on one pretrained trajectory."""

import time
import torch
from torch.nn import functional as F
from experiments.rare_arc.qwen import native
from .qwen_grid import SEED, Tower, capture, tower
from .qwen_long import LongRun, enable_fast_path
from .greedy_bank import greedy, retain, K

STEPS = 256
COLD = 192
PEAK = 1e-5


def beta(step):
    """Inverse temperature. None means exact argmax, including tie breaking."""
    return step / (COLD - step) if step < COLD else None


@torch.no_grad()
def annealed(lm, head, prompts, b, rng):
    if b is None:
        return greedy(lm, head, prompts)
    if b == 0:
        suffix = torch.randint(
            len(head), (len(prompts), 5), device=prompts.device, generator=rng
        )
        return torch.cat((prompts, suffix), dim=1)
    ids = prompts
    for _ in range(5):
        h = lm(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        z = F.linear(h, head)
        # Subtract maxima before the Gumbel-max draw, using only the sampling RNG.
        z.sub_(z.amax(-1, keepdim=True)).mul_(b)
        z.sub_(torch.empty_like(z).exponential_(generator=rng).log_())
        ids = torch.cat((ids, z.argmax(-1, keepdim=True)), dim=1)
        del z
    return ids


@torch.no_grad()
def build(out, commit):
    t0 = time.monotonic()
    out.mkdir(exist_ok=False)
    torch.manual_seed(SEED)
    rng = torch.Generator(device="cuda").manual_seed(SEED + 444)
    c = Tower(lr=PEAK)
    cfg = dict(
        steps=STEPS,
        cold=COLD,
        beta=[beta(t) for t in range(STEPS + 1)],
        peak_lr=PEAK,
        query_activations=False,
        prompt_length=8,
        contexts=K,
        draws=5,
        seed=SEED,
        subject="Qwen3.5-0.8B pretrained",
        frozen_tied_head=True,
    )
    native.write(out / "config.json", cfg)

    def report(index, stage):
        r = dict(index=index, stage=stage, seconds=round(time.monotonic() - t0, 1))
        native.write(out / "progress.json", r)
        print(r, flush=True)
        commit()

    report(0, "Loading pretrained Qwen")
    lm = tower(False)
    enable_fast_path(lm)
    assert not lm.embed_tokens.weight.requires_grad
    head = lm.embed_tokens.weight.detach()
    plan = LongRun(STEPS, rows=STEPS)
    plan.peak_lr = PEAK
    plan.gain = 1.0
    text = plan.prepare(lm, head, c, SEED, out)
    pool = plan.dev[128:, :32].reshape(-1, 8)
    g = torch.Generator().manual_seed(SEED + 123)
    prompts = pool[torch.randperm(len(pool), generator=g)[:1088]]
    assert native.safe(prompts).all() and native.safe(text).all()
    proj = torch.randn(head.size(1), 64, device="cuda") / head.size(1) ** 0.5
    sketch = torch.randn(len(head), 64, device="cuda") / len(head) ** 0.5
    initial = torch.cat([capture(lm, x, proj)[1] for x in text[1:, :-1].split(32)])
    rows = []
    paths = []
    for t in range(STEPS + 1):
        if t:
            pre, taps, _, _, _, before = plan.advance(lm, head, t, proj)
            post, _ = capture(lm, text[t : t + 1, :-1], proj)
            rows.append(
                torch.cat(
                    (
                        initial[t - 1],
                        taps[0],
                        pre[0],
                        post[0],
                        (before @ sketch) / 16,
                        (F.linear(post[0], head) @ sketch) / 16,
                        pre.new_full((32, 1), plan.lr(t)),
                    ),
                    -1,
                ).cpu()
            )
        hard = greedy(lm, head, prompts)
        soft = hard if t >= COLD else annealed(lm, head, prompts, beta(t), rng)
        paths.append(torch.stack([hard, soft]).cpu())
        if t % 8 == 0 or t == 1:
            report(t + 1, "Generating matched continuations")
    all_paths = torch.stack(paths).flatten(0, 1)
    keep, excluded = retain(all_paths, K)
    assert (keep[:, :, :8] == keep[0:1, :, :8]).all()
    y = keep[:, :, 8:].reshape(STEPS + 1, 2, K, 5)
    assert torch.equal(y[COLD:, 0], y[COLD:, 1])
    native.save(out / "winners.pt", y[:, 0].clone())
    native.save(out / "annealed.pt", y[:, 1].clone())
    native.save(out / "teacher_prompts.pt", keep[0, :, :8].clone())
    native.save(
        out / "history.pt",
        dict(
            text=text[1:].cpu(),
            features=torch.stack(rows),
            steps=torch.arange(1, STEPS + 1),
        ),
    )
    native.save(
        out / "qwen_final.pt", dict(model=lm.state_dict(), step=STEPS, seed=SEED)
    )
    cfg.update(
        excluded=excluded,
        distinct_prompts=len(keep[0, :, :8].unique(dim=0)),
        validation=plan.validation,
        checks=plan.checked,
        distinct=[len(a.unique(dim=0)) for a in y[:, 0]],
    )
    native.write(out / "config.json", cfg)
    report(257, "Verified")
    return dict(
        ce_before=plan.validation[0]["ce"],
        ce_after=plan.validation[-1]["ce"],
        excluded=excluded,
    )
