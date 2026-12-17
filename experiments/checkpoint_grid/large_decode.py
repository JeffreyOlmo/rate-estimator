"""Full precision greedy and temperature draws with standard recurrent/attention caches."""

import time

import torch
from torch.nn import functional as F

from .large_data import BASE
from .qwen_grid import tower
from .qwen_long import enable_fast_path
from .greedy_bank import greedy
from experiments.rare_arc.qwen import native


@torch.no_grad()
def cached(lm, head, x, b=None, g=None):
    ids = x
    current = x
    past = None
    if b == 0:
        return torch.cat(
            (x, torch.randint(len(head), (len(x), 5), device=x.device, generator=g)), 1
        )
    for _ in range(5):
        out = lm(input_ids=current, use_cache=True, past_key_values=past)
        past = out.past_key_values
        if past is None:
            raise RuntimeError("Cache unavailable")
        z = F.linear(out.last_hidden_state[:, -1], head)
        if b is not None:
            z.sub_(z.amax(-1, keepdim=True)).mul_(b)
            z.sub_(torch.empty_like(z).exponential_(generator=g).log_())
        current = z.argmax(-1, keepdim=True)
        del z, out
        ids = torch.cat((ids, current), 1)
    return ids


def endpoint(root):
    lm = tower(False)
    state = torch.load(
        root / BASE / "qwen_final.pt", map_location="cpu", weights_only=True
    )
    assert state["step"] == 256
    lm.load_state_dict(state["model"], strict=True)
    return lm.eval().requires_grad_(False)


@torch.no_grad()
def pilot(out, commit):
    out.mkdir(exist_ok=True)
    lm = endpoint(out.parent)
    head = lm.embed_tokens.weight.detach()
    x = torch.load(
        out.parent / BASE / "teacher_prompts.pt", map_location="cpu", weights_only=True
    ).cuda()
    ref = torch.load(
        out.parent / BASE / "winners.pt", map_location="cpu", weights_only=True
    )[-1].cuda()
    scores = {}
    for n in [256, 512, 1024]:
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        for _ in range(2):
            got = torch.cat([cached(lm, head, a) for a in x.split(n)])[:, 8:]
        torch.cuda.synchronize()
        scores[str(n)] = dict(
            seconds=(time.monotonic() - t) / 2,
            match=(got == ref).all(-1).sum().item(),
            peak=torch.cuda.max_memory_allocated() / 1e9,
        )
        print(n, scores, flush=True)
    enable_fast_path(lm)
    base = greedy(lm, head, x)[:, 8:]
    scores["reference_match"] = (base == ref).all(-1).sum().item()
    native.write(out / "pilot.json", scores)
    commit()
    return scores


@torch.no_grad()
def generate(out, key, commit):
    import json
    from .large_data import SEED as DATA_SEED, TEST_PER, TRAIN_PER
    from .qwen_grid import SEED, Tower
    from .qwen_long import LongRun, short_delta
    from .temperature_bank import PEAK, beta

    start = time.monotonic()
    inputs = json.loads((out / "inputs.json").read_text())
    src = out / (key + "_inputs.pt")
    assert native.sha(src) == inputs["shards"][key]
    x = torch.load(src, map_location="cpu", weights_only=True)
    is_train = key.startswith("train_")
    result = out / (key + ".pt")
    status = out / (key + "_status.json")
    if status.exists() and result.exists():
        meta = json.loads(status.read_text())
        if meta.get("sha256") == native.sha(result):
            return meta

    def report(done, **extras):
        info = dict(
            key=key, done=done, seconds=round(time.monotonic() - start, 2), **extras
        )
        native.write(status, info)
        print(info, flush=True)
        commit()
        return info

    report(0)

    def load(file):
        return torch.load(file, map_location="cpu", weights_only=True)

    rejected = 0
    if is_train:
        torch.manual_seed(SEED)
        gen = torch.Generator(device="cuda").manual_seed(DATA_SEED + int(key[-2:]))
        lm = tower(False)
        modules = [a.linear_attn for a in lm.layers if hasattr(a, "linear_attn")]
        full = modules[0].chunk_gated_delta_rule
        enable_fast_path(lm)
        head = lm.embed_tokens.weight.detach()
        plan = LongRun(256, rows=256)
        plan.peak_lr = PEAK
        plan.gain = 1.0
        replay = out / (key + "_replay")
        replay.mkdir(exist_ok=True)
        text = plan.prepare(lm, head, Tower(lr=PEAK), SEED, replay)
        hist = load(out / "subject_history.pt")
        assert torch.equal(text[1:].cpu(), hist["text"])
        proj = torch.randn(head.size(1), 64, device="cuda") / head.size(1) ** 0.5
        original = json.loads((out / "subject_subject_metrics.json").read_text())
        parts = []
        for t, row in enumerate(x):
            if t:
                for layer in modules:
                    layer.chunk_gated_delta_rule = short_delta
                plan.advance(lm, head, t, proj)
                if (
                    abs(plan.records[-1]["ce"] - original["records"][t - 1]["ce"])
                    > 1e-5
                ):
                    raise ArithmeticError(f"replay mismatch at {t}")
            for layer in modules:
                layer.chunk_gated_delta_rule = full
            p = row[:, :8].long().cuda()
            hard = cached(lm, head, p)
            soft = hard if beta(t) is None else cached(lm, head, p, beta(t), gen)
            mask = (native.safe(hard) & native.safe(soft)).cpu()
            rejected += int((~mask).sum())
            use = mask.nonzero().flatten()[:TRAIN_PER]
            if len(use) != TRAIN_PER:
                raise ValueError("Reserve exhausted")
            parts.append(
                torch.cat(
                    [
                        row[use],
                        hard[:, 8:].int().cpu()[use],
                        soft[:, 8:].int().cpu()[use],
                    ],
                    1,
                )
            )
            if (t + 1) % 64 == 0 or t == 0:
                report((t + 1) * TRAIN_PER)
        # Check native checkpoint identity independently of decoding.
        endpoint_state = load(out.parent / BASE / "qwen_final.pt")["model"]
        for name, w in lm.state_dict().items():
            if not torch.equal(endpoint_state[name].cuda(), w):
                raise ArithmeticError("Body mismatch at " + name)
        arr = torch.stack(parts)
        assert torch.equal(arr[192:, :, 10:15], arr[192:, :, 15:])
        assert arr.shape == (257, TRAIN_PER, 20)
        done = 257 * TRAIN_PER
    else:
        lm = endpoint(out.parent)
        head = lm.embed_tokens.weight.detach()
        parts = []
        for i, batch in enumerate(x.split(1024)):
            seq = cached(lm, head, batch[:, :8].long().cuda())
            mask = native.safe(seq).cpu()
            rejected += int((~mask).sum())
            parts.append(torch.cat([batch, seq[:, 8:].int().cpu()], 1)[mask])
            if i % 96 == 0:
                report((i + 1) * 1024)
        arr = torch.cat(parts)[:TEST_PER].contiguous()
        assert arr.shape == (TEST_PER, 15)
        done = TEST_PER
    native.save(result, arr)
    return report(
        done,
        rejected=rejected,
        sha256=native.sha(result),
        shape=list(arr.shape),
        input_sha256=inputs["shards"][key],
    )
