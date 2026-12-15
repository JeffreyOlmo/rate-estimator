"""Steady-state cost checks. These disposable fits never select a reported model."""

import time
import torch
import numpy as np
from torch.nn import functional as F
from .common import readpt, generator, save_json, safe
from .gelu import build, relpath, dataset
from .dual import Config
from .lab import S, N, random_parameters, kernels, network, sample_cat
from .meta import settings, load_files, Step, stream_inputs
from .subject_access import model_for
from .real_data import assets, log_factors
from .evaluation import isolated


def elapsed(fn, n, rep=5, warm=8):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rep):
        t = time.monotonic()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        times.append((time.monotonic() - t) * 1000 / n)
    return dict(
        milliseconds=times, median=float(np.median(times)), iterations=n, warmup=warm
    )


def teacher_timing(subjects):
    g = generator(8366)
    p = torch.nn.Parameter(random_parameters(subjects, g, "cuda"))
    source = kernels(subjects, g, "cuda")
    opt = torch.optim.AdamW([p], lr=0.012, weight_decay=0.008, fused=True)

    def run():
        y = sample_cat(source, torch.rand(subjects, N, 1, device="cuda", generator=g))
        opt.zero_grad(set_to_none=True)
        logits, _ = network(p)
        F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
        opt.step()

    return elapsed(run, 100)


def estimator_timing(bank, options):
    cfg = settings(options)
    model = model_for(cfg).cuda()
    step = Step(model, cfg)
    t = 0

    def run():
        nonlocal t
        ins = stream_inputs(cfg, bank, t)
        t += 1
        step(ins, t)

    return elapsed(run, 80)


def vectorized(model, ids, law, n):
    """Exactly the isolated query, parallelizing positions with independent masks."""
    m = ids.size(1) - n
    size = len(ids)
    pos = torch.arange(n + m, device=ids.device)
    cut = torch.arange(n, n + m, device=ids.device).repeat_interleave(size)
    tokens = ids.repeat(m, 1)
    h = model(tokens, (pos[None] < n) | (pos[None] >= cut[:, None]), law)
    index = torch.arange(size * m, device=ids.device)
    z = model.head.logp(h[index, cut], tokens[index, cut])
    return z.view(m, size).T.double()


def graphed(fn, expected):
    """Exclude capture and host dispatch on both sides of an inference comparison."""
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=st):
            result = fn()
    torch.cuda.current_stream().wait_stream(st)
    graph.replay()
    torch.testing.assert_close(result, expected, atol=0.0003, rtol=2e-5)
    return elapsed(graph.replay, 12, rep=5, warm=3)


@torch.no_grad()
def compare_native(out, cfg):
    subj, _ = assets()
    records = []
    banks = dataset(out, cfg, ["dev"])
    key = cfg["frozen"]
    saved = readpt(relpath(out, key) / "best.pt")
    model = build(Config.from_checkpoint(saved["spec"]), saved["cfg"], subj)
    model.load_state_dict(saved["model"])
    model.eval()
    for i in (0, 4, 6, 7):
        b = banks[i]
        law = torch.tensor([i], device="cuda")
        n = b["n"]
        for size in (1, 128):
            ids = b["dev"][:size]
            prompts = ids[:, :n].roll(1, 0)
            valid = safe(torch.cat([prompts, ids[:, n:]], 1))
            prompts = torch.where(valid[:, None], prompts, ids[:, :n])

            def learned():
                return isolated(model, ids, law, n)

            def forced():
                # One i.i.d. prompt per query. No subject output sampling or
                # early stopping, since the specified text is teacher-forced.
                return log_factors(subj, prompts, ids[:, n:])

            if cfg.get("optimized"):

                def grouped():
                    return vectorized(model, ids, law, n)

                ref = learned()
                torch.testing.assert_close(grouped(), ref, atol=0.0003, rtol=2e-5)
                records.append(
                    dict(
                        law=b["law"],
                        batch=size,
                        estimator=graphed(learned, ref),
                        vectorized=graphed(grouped, ref),
                        one_pass=graphed(forced, forced()),
                    )
                )
                continue
            records.append(
                dict(
                    law=b["law"],
                    batch=size,
                    estimator=elapsed(learned, 10, warm=3),
                    one_pass=elapsed(forced, 10, warm=3),
                )
            )
    return records


def run(stage, out, cfg, commit):
    torch.manual_seed(7381831)
    if cfg.get("optimized"):
        info = {"inference": compare_native(out, cfg)}
        save_json(out / "timings.json", info)
        return info
    (bank,) = load_files(relpath(out, cfg["teachers"]), ["history"])
    info = {"teacher-" + str(k): teacher_timing(k) for k in (1, S)}
    for name, mode, access in [
        ("local", "local", "weights"),
        ("direct", "direct", "weights"),
        ("edges", "local", "edges"),
        ("wired", "local", "wired"),
    ]:
        info[name] = estimator_timing(
            bank,
            dict(access=access, mode=mode, width=64 if access == "weights" else 32),
        )
        print(name, info[name]["median"], flush=True)
    info["inference"] = compare_native(out, cfg)
    save_json(out / "timings.json", info)
    return info
