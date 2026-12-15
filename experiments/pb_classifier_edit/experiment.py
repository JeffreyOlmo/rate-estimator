"""Constrained likelihood-ratio edit on full stopped responses, without token steering."""

import io
import json
import time
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.qwen_rate_edit import edit, natural
from experiments.interpreter_study.behaviors import STOP, classify, BEHAVIORS
from .panel import LABELS, FOCUS, DELTA, SEED

DATA = Path("/data")
WKEY = "model.language_model.layers.23.mlp.down_proj.weight"
SIZE = 512
BATCH = 256
DRAWS = 8192


def read_banks():
    banks = []
    for pid in FOCUS:
        with np.load(DATA / (pid + ".npz")) as f:
            b = {k: f[k] for k in f.files}
        assert list(b["labels"]) == list(LABELS)
        for stage in ("fit", "predict"):
            for j in range(3):
                key = stage + str(j)
                assert b[key + "_y"][:, j].all() and len(b[key]) >= SIZE
                idx = b[key + "_rows"]
                assert (
                    ((idx >= 100000) & (idx < 600000)).all()
                    if stage == "fit"
                    else (idx >= 600000).all()
                )
        banks.append(b)
    return banks


class Subject:
    fisher = natural.Contexts.fisher
    check_drift = natural.Contexts.check_drift

    def __init__(self, lm):
        self.lm = lm
        self.proj = lm.layers[-1].mlp.down_proj
        self.orig = self.proj.weight.detach().float()
        self.embedding = lm.embed_tokens.weight.detach().float()
        self.handles = []

        def record(key):
            def capture(mod, args):
                setattr(self, key, args[0])

            return capture

        self.handles.append(
            lm.layers[-1].post_attention_layernorm.register_forward_pre_hook(
                record("residual")
            )
        )
        self.handles.append(self.proj.register_forward_pre_hook(record("features")))

    @torch.no_grad()
    def read(self, b, seq):
        p = torch.as_tensor(b["prompt"], device="cuda")
        y = torch.as_tensor(seq, device="cuda", dtype=torch.long)
        full = torch.cat((p.expand(len(y), -1), y), 1)
        assert not ((full[:, :-1] == 21826) & (full[:, 1:] == 1636)).any()
        self.lm(full[:, :-1].clamp_min(0), use_cache=False)
        return self.residual[:, -50:], self.features[:, -50:], y

    @torch.no_grad()
    def contexts(self, banks, stage):
        vals = []
        for b in banks:
            for xy in np.array_split(b[stage + "ctx"], 10):
                r, x, y = self.read(b, xy)
                j = (torch.rand(len(x), device="cuda") * (y >= 0).sum(1)).long()
                ix = torch.arange(len(y), device="cuda")
                vals.append((r[ix, j], x[ix, j]))
        return tuple(torch.cat(z).float() for z in zip(*vals))

    @torch.no_grad()
    def pack(self, banks, stage):
        blocks = []
        for j in range(3):
            for b in banks:
                for y in np.split(b[stage + str(j)][:SIZE], SIZE // 64):
                    blocks.append(tuple(t.contiguous() for t in self.read(b, y)))
        return tuple(torch.cat(z) for z in zip(*blocks))

    def likelihood(self, r, x, y, w):
        z = self.lm.norm(r.float() + F.linear(x.float(), w))
        logits = z @ self.embedding.T
        return logits.log_softmax(-1).gather(1, y[:, None])[:, 0]

    def vector(self, pack, w, prompt_weights=None):
        # Store sequence log likelihood, including the first stop. No loss on padding.
        r, x, y = pack
        n = len(y)
        result = w.new_zeros(y.shape, dtype=torch.double)
        jac = []
        for j in range(3):
            total = torch.zeros_like(w) if prompt_weights is not None else None
            begin = j * n // 3
            for i in range(begin, begin + n // 3, 24):
                end = min(i + 24, begin + n // 3)
                sub = y[i:end]
                mask = sub >= 0
                leaf = w.detach().requires_grad_(total is not None)
                lp = self.likelihood(r[i:end][mask], x[i:end][mask], sub[mask], leaf)
                result[i:end][mask] = lp.detach().double()
                if total is not None:
                    wt = prompt_weights[j].repeat_interleave(SIZE)[
                        i - begin : end - begin
                    ]
                    grad = torch.autograd.grad(
                        (lp * wt[:, None].expand_as(mask)[mask]).sum(), leaf
                    )[0]
                    total.add_(grad)
            if total is not None:
                jac.append(total.flatten())
        return result.sum(1).view(3, len(FOCUS), SIZE), torch.stack(
            jac
        ) if jac else None

    @torch.no_grad()
    def verify(self, b, weight):
        r, x, y = self.read(b, b["fit0"][:3])
        valid = y >= 0
        out = []
        for w in (self.orig, weight):
            lp = self.likelihood(r[valid], x[valid], y[valid], w)
            # Apply the replacement in the real tower, rather than replay from cache.
            handle = self.proj.register_forward_hook(
                lambda m, a, z: F.linear(a[0].float(), w)
            )
            try:
                seq = torch.cat(
                    (torch.as_tensor(b["prompt"], device="cuda").expand(len(y), -1), y),
                    1,
                )
                h = self.lm(
                    seq[:, :-1].clamp_min(0), use_cache=False
                ).last_hidden_state[:, -50:][valid]
                cur = (
                    (h @ self.embedding.T)
                    .log_softmax(-1)
                    .gather(1, y[valid][:, None])[:, 0]
                )
            finally:
                handle.remove()
            err = float((cur - lp).abs().max())
            assert err < 3.0e-4, err
            out.append(err)
        return out


def directions(g, metric):
    normed = F.normalize(g, dim=1)
    dual, stats = metric.inverse(normed)
    prod = g.double() @ dual.double().T
    basis = (torch.linalg.inv(prod.T) @ dual.double()).float()
    err = float(
        (g.double() @ basis.double().T - torch.eye(3, device=g.device)).abs().max()
    )
    assert err < 1e-3
    return basis, dict(stats, identity_error=err)


def transport(before, after, rates):
    ratio = (after - before).exp()
    by_prompt = ratio.mean(-1) * rates
    mass = ratio * rates[..., None]
    ess = mass.sum((1, 2)).square() / mass.square().sum((1, 2))
    relse = (mass.var(-1).sum(-1) / ratio.shape[-1]).sqrt() / mass.mean(-1).sum(-1)
    return by_prompt, dict(
        rates=by_prompt.tolist(),
        mean=by_prompt.mean(1).tolist(),
        ess=ess.tolist(),
        se_conditional=(relse * by_prompt.mean(1)).tolist(),
        max_ratio=ratio.amax((1, 2)).tolist(),
    )


def solve(model, banks, metric, rates):
    pack = model.pack(banks, "fit")
    # For each classifier sample full trajectories uniformly among successes per
    # prompt. Differentiate the normalized probability at every realized token.
    base, g = model.vector(pack, model.orig, rates / rates.sum(1, keepdim=True) / SIZE)
    basis, meta = directions(g, metric)
    diag = []
    target = base.new_tensor([DELTA, 0.0, 0.0])
    c = target.clone()
    inv = torch.eye(3, dtype=base.dtype, device=base.device)
    last = None
    for it in range(6):
        w = model.orig + (c.float() @ basis).reshape_as(model.orig)
        norm = float((w - model.orig).norm() / model.orig.norm())
        assert 0 < norm < 0.02, norm
        after, _ = model.vector(pack, w)
        values, info = transport(base, after, rates)
        error = (values.mean(1) / rates.mean(1)).log() - target
        diag.append(dict(info, log_error=error.tolist(), coeff=c.tolist(), norm=norm))
        print("Fit", it, diag[-1], flush=True)
        if float(error.abs().max()) < 0.002:
            break
        if last is not None:
            x0, e0 = last
            dx, dy = c - x0, error - e0
            inv = inv + torch.outer(dx - inv @ dy, dy) / dy.square().sum().clamp_min(
                1e-20
            )
        last = (c, error)
        c = c - (inv @ error).clamp(-0.45, 0.45)
    assert float(error.abs().max()) < 0.015
    return w, dict(metric=meta, history=diag)


@torch.no_grad()
def paired(model, weight, b, n, seed):
    # A shared Gumbel field per independent pair and position preserves each
    # marginal categorical distribution even after the two prefixes diverge.
    g = torch.Generator(device="cuda").manual_seed(seed)
    p = torch.as_tensor(b["prompt"], device="cuda")

    def dual(module, args, output):
        a, c = args[0].float().chunk(2)
        return torch.cat([F.linear(a, model.orig), F.linear(c, weight)])

    handle = model.proj.register_forward_hook(dual)
    chunks = []
    try:
        for t in range(0, n, BATCH):
            bs = min(BATCH, n - t)
            cache = None
            ids = p.expand(2 * bs, -1)
            done = torch.zeros(2 * bs, device="cuda", dtype=torch.bool)
            y = torch.full((2 * bs, 50), -1, dtype=torch.long, device="cuda")
            for j in range(50):
                out = model.lm(ids, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                score = (out.last_hidden_state[:, -1] @ model.embedding.T).view(
                    2, bs, -1
                )
                noise = torch.empty_like(score[0]).exponential_(generator=g).log_()
                token = score.sub_(noise).argmax(2).flatten()
                y[:, j] = torch.where(done, -1, token)
                done |= (token == STOP[0]) | (token == STOP[1])
                ids = token[:, None]
            chunks.append(y.view(2, bs, 50).int().cpu())
            if t == 0 or (t + bs) % 2048 == 0:
                print(
                    "Paired draws",
                    t + bs,
                    "elapsed",
                    round(time.monotonic() - START),
                    flush=True,
                )
    finally:
        handle.remove()
    return torch.cat(chunks, 1).numpy()


def measure(tok, b, draws):
    x = np.broadcast_to(b["prompt"], (*draws.shape[:2], len(b["prompt"])))
    whole = np.concatenate((x, draws), axis=2)
    ok = ~((whole[:, :, :-1] == 21826) & (whole[:, :, 1:] == 1636)).any(-1)
    order = [BEHAVIORS.index(k) for k in LABELS]
    answers = []
    for y, keep in zip(draws, ok):
        hit = np.zeros((len(y), len(LABELS)), dtype=np.uint8)
        hit[keep] = classify(tok, y[keep].tolist())[:, order]
        answers.append(hit)
    return np.stack(answers), ok


def run():
    global START
    from safetensors.torch import save
    from tokenizers import Tokenizer

    START = time.monotonic()
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    tok = Tokenizer.from_file(str(DATA / "qwen/tokenizer.json"))
    banks = read_banks()
    record = json.loads((DATA / "predictions.json").read_text())
    assert record["labels"] == list(LABELS)
    for pid in FOCUS:
        assert (
            hashlib.sha256((DATA / (pid + ".npz")).read_bytes()).hexdigest()
            == record["predictions"][pid]["training_sha256"]
        )
    rates = torch.tensor(
        [record["predictions"][p]["estimate"][:3] for p in FOCUS],
        device="cuda",
        dtype=torch.double,
    ).T.contiguous()
    model = Subject(edit.subject())
    original = edit.sha(model.orig)
    assert (
        original == "1640554d92cac51c16b443c1e61f0765e11b97b166f4edf0e3124aa55be0ced6"
    )
    print("Loaded pinned Qwen", original, torch.cuda.get_device_name(), flush=True)
    fisher = model.fisher(model.contexts(banks, "fit"))
    w, meta = solve(model, banks, fisher, rates)
    edited = edit.sha(w)
    info = dict(
        arms=["base", "edited"],
        labels=LABELS,
        prompts=FOCUS,
        original=original,
        edited=edited,
        seed=SEED,
        draws=DRAWS,
        proposal_per_group=SIZE,
        base=rates.tolist(),
        target_log_change=[DELTA, 0.0, 0.0],
        fit=meta,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    info["max_verify_error"] = model.verify(banks[0], w)
    held = model.contexts(banks, "predict")
    drift = model.check_drift(held, [model.orig, w])
    assert np.isfinite(drift).all()
    info["kl_tv"] = drift.mean(0)[0].tolist()
    check = model.pack(banks, "predict")
    _, info["prediction"] = transport(
        model.vector(check, model.orig)[0], model.vector(check, w)[0], rates
    )
    del check, held
    print(
        "Before new sampling",
        info["prediction"],
        info["kl_tv"],
        time.monotonic() - START,
        flush=True,
    )
    yield "edit.json", json.dumps(info, allow_nan=False, indent=2).encode()
    yield "replacement.safetensors", save({WKEY: w.cpu().contiguous()})
    for handle in model.handles:
        handle.remove()
    del model.features, model.residual
    torch.cuda.empty_cache()
    for j, (pid, b) in enumerate(zip(FOCUS, banks)):
        samples = paired(model, w, b, DRAWS, SEED + 1 + j)
        hits, keep = measure(tok, b, samples)
        print(
            pid,
            "eligible",
            keep.sum(1),
            "classifier hits",
            hits.sum(1),
            time.monotonic() - START,
            flush=True,
        )
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            draws=samples,
            labels=hits,
            keep=keep,
            prompt=b["prompt"],
            seed=SEED + 1 + j,
            weight=edited,
        )
        yield pid + ".npz", buf.getvalue()
