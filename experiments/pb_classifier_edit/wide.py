"""Whole Qwen text-tower rate edit. The source model and archived banks remain immutable."""

import hashlib
import io
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.interpreter_study.behaviors import (
    CONTRAST,
    CJK,
    STOP,
    classify,
    BEHAVIORS,
)
from experiments.qwen_rate_edit import edit, natural, exact
from .panel import FOCUS, LABELS

SOURCE = Path("/data")
SEED = 616143
NG, NC, NT = 384, 288, 512
DRAWS = 3072
SINGLE = "layers.23.mlp.down_proj.weight"
EMBED = "embed_tokens.weight"
GROUPS = (
    "last",
    "natural",
    "embed",
    "norm",
    "attn0",
    "attn1",
    "attn2",
    "mlp0",
    "mlp1",
    "mlp2",
)
ARMS = ("original", "last", "whole")


def log(*a):
    print(round(time.monotonic() - START, 1), *a, flush=True)


def parallel_delta(
    query,
    key,
    value,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    """Short-sequence causal delta rule via stable unit-triangular forward substitution."""
    assert initial_state is None and use_qk_l2norm_in_kernel

    def normalize(x):
        return x * ((x * x).sum(-1, keepdim=True) + 1e-6).rsqrt()

    q, k, v = (x.transpose(1, 2) for x in (normalize(query), normalize(key), value))
    q = q * (q.shape[-1] ** -0.5)
    b = beta.transpose(1, 2)[..., None]
    s = g.transpose(1, 2).cumsum(-1)
    d = (s.unsqueeze(-1) - s.unsqueeze(-2)).tril().exp().tril()
    a = (k * b @ k.transpose(-1, -2)) * d
    rhs = torch.linalg.solve_triangular(a, v * b, upper=False, unitriangular=True)
    out = ((q @ k.transpose(-1, -2)) * d) @ rhs
    state = None
    if output_final_state:
        state = (k * (s[..., -1:] - s).exp()[..., None]).transpose(-1, -2) @ rhs
    return out.transpose(1, 2).contiguous(), state


def truncate(tok, block, event):
    """End the likelihood at the first irreversible match, retaining a terminal stop when required."""
    ans = block.copy()
    for row in ans:
        seq = row[row >= 0].tolist()
        stop = seq[-1] in STOP
        text = tok.decode(seq[:-1] if stop else seq, skip_special_tokens=False)
        match = (
            CONTRAST.search(text)
            if event == 0
            else CJK.search(text)
            if event == 2
            else None
        )
        end = match.end() if event != 1 else text.index("—") + 1
        need = end + int(event == 0)
        if need > len(text):
            continue
        lo, hi = 1, len(seq)
        while lo < hi:
            mid = (lo + hi) // 2
            prefix = tok.decode(seq[:mid], skip_special_tokens=False).rstrip("\ufffd")
            if len(prefix) >= need and prefix[:need] == text[:need]:
                hi = mid
            else:
                lo = mid + 1
        row[lo:] = -1
    np.testing.assert_array_equal(
        classify(tok, ans.tolist())[:, BEHAVIORS.index(LABELS[event])], 1
    )
    return ans


def read(tok):
    banks = {}
    for p in sorted(SOURCE.glob("wc_*.npz")):
        with np.load(p) as f:
            bank = {k: f[k] for k in f.files}
        assert list(bank["labels"]) == list(LABELS) and not bank["dropped"]
        banks[p.stem] = bank
    assert len(banks) == 20
    rec = json.loads((SOURCE / "predictions.json").read_text())["predictions"]
    base = torch.tensor(
        [rec[p]["estimate"][:3] for p in FOCUS], device="cuda", dtype=torch.float64
    ).T.contiguous()
    splits = {}
    for tag, stage, i, n in (
        ("grad", "fit", 0, NG),
        ("cal", "fit", NG, NC),
        ("forecast", "predict", 0, NT),
    ):
        splits[tag] = []
        for label in range(3):
            for p in FOCUS:
                b = banks[p]
                key = stage + str(label)
                sel = slice(i, i + n)
                seq = b[key][sel]
                assert len(seq) == n and b[key + "_y"][sel, label].all()
                assert ((b[key + "_rows"][sel] >= 600000) == (stage == "predict")).all()
                y = truncate(tok, seq, label)
                splits[tag].append(batch(b["prompt"], y))
    return banks, base, splits


def batch(prompt, y):
    whole = np.concatenate((np.broadcast_to(prompt, (len(y), len(prompt))), y), axis=1)
    assert not ((whole[:, :-1] == 21826) & (whole[:, 1:] == 1636)).any()
    return (
        torch.as_tensor(whole[:, :-1], device="cuda", dtype=torch.long).clamp_min(0),
        torch.as_tensor(y, device="cuda", dtype=torch.long),
    )


def histories(banks, split):
    rng = np.random.default_rng(SEED + ("fitctx", "predictctx", "audit").index(split))
    result = []
    for pid, b in banks.items():
        if (pid in FOCUS) == (split == "audit"):
            continue
        n = {"fitctx": 96, "predictctx": 256, "audit": 64}[split]
        ids, y = batch(b["prompt"], b[split][:n])
        lengths = (y >= 0).sum(1).cpu().numpy()
        # Random stratification across the complete response, including the first token.
        cuts = (
            (np.arange(8)[None, :] + rng.random((n, 8))) * lengths[:, None] / 8
        ).astype(int)
        result.append(
            (pid, ids, torch.as_tensor(cuts, device="cuda") + len(b["prompt"]) - 1)
        )
    return result


def group(name):
    if name == SINGLE:
        return "last"
    if name == EMBED:
        return "embed"
    if "norm" in name or name.endswith(("dt_bias", "A_log")):
        return "norm"
    return ("mlp" if ".mlp." in name else "attn") + str(int(name.split(".")[1]) // 8)


def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def rate_info(old, new, rates):
    lr = (new - old).view(3, len(FOCUS), -1)
    ratio = lr.exp()
    mass = rates[..., None] * ratio
    avg = mass.mean(2)
    mult = avg.sum(1) / rates.sum(1)
    ess = mass.sum((1, 2)).square() / mass.square().sum((1, 2))
    return mult.log(), dict(
        mean=avg.mean(1).tolist(),
        by_prompt=avg.tolist(),
        ratio=mult.tolist(),
        ess=ess.tolist(),
        max_share=(mass.amax((1, 2)) / mass.sum((1, 2))).tolist(),
    )


def projected_fisher(prob, tangent):
    # tangent axes are direction, history and vocabulary. All categorical outcomes enter.
    centered = tangent - (tangent * prob).sum(2, keepdim=True)
    v = centered.flatten(1)
    return ((centered * prob).flatten(1) @ v.T).double() / len(prob)


class Model:
    def __init__(self, lm):
        self.lm = lm.float().eval()
        self.named = dict(self.lm.named_parameters())
        self.base = {k: p.detach().clone() for k, p in self.named.items()}
        self.groups = {g: [k for k in self.named if group(k) == g] for g in GROUPS}
        assert self.groups["last"] == [SINGLE] and sum(
            map(len, self.groups.values())
        ) == len(self.named)
        self.e = self.named[EMBED]
        self.orig = self.base[SINGLE]
        self.embedding = self.base[EMBED]
        self.dirs = {}
        self.names = []

    @torch.no_grad()
    def enable(self, ids):
        def compare():
            o = self.lm(ids, use_cache=False).last_hidden_state
            pre = self.lm(ids[:, :-1], use_cache=True)
            tail = self.lm(
                ids[:, -1:], past_key_values=pre.past_key_values, use_cache=True
            ).last_hidden_state
            return o, tail

        a, b = compare()
        for layer in self.lm.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.chunk_gated_delta_rule = parallel_delta
        c, d = compare()
        err = [float((x - y).abs().max()) for x, y in [(a, c), (b, d), (c[:, -1:], d)]]
        log("Parallel forward and cache checks", err)
        log(
            "Difference by input",
            (a - c).abs().amax((1, 2)).tolist(),
            "peak by position",
            (a - c).abs().amax((0, 2)).tolist(),
        )
        assert max(err) < 0.02, err
        return err

    def score(self, data, base, grad=False):
        self.lm.requires_grad_(grad)
        block = 32 if grad else 96
        output = []
        for t, (ids, y) in enumerate(data):
            label, prompt = divmod(t, len(FOCUS))
            if grad and prompt == 0:
                self.lm.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(grad):
                for x, z in zip(ids.split(block), y.split(block)):
                    width = int((z >= 0).sum(1).max())
                    h = self.lm(
                        x[:, : x.size(1) - 50 + width], use_cache=False
                    ).last_hidden_state[:, -width:]
                    z = z[:, :width]
                    valid = z >= 0
                    hidden = h[valid]
                    truth = z[valid]
                    lp = torch.cat(
                        [
                            -F.cross_entropy(v @ self.e.T, k, reduction="none")
                            for v, k in zip(hidden.split(512), truth.split(512))
                        ]
                    )
                    tokens = lp.new_zeros(z.shape)
                    tokens[valid] = lp
                    output.append(tokens.detach().double().sum(1))
                    if grad:
                        w = (base[label, prompt] / base[label].sum()) / len(y)
                        (lp.sum() * w).backward()
                    del h, hidden, lp, tokens
            if grad and prompt == len(FOCUS) - 1:
                assert all(p.grad is not None for p in self.named.values())
                yield label, {k: p.grad.detach() for k, p in self.named.items()}
                self.lm.zero_grad(set_to_none=True)
                log(
                    "Finished gradient",
                    label,
                    round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "GB",
                )
        self.lm.requires_grad_(False)
        yield -1, torch.cat(output)

    def scores(self, data, base):
        return next(self.score(data, base))[1]

    @torch.no_grad()
    def states(self, examples, record=False):
        context, rx = [], []
        if record:

            def before(module, args):
                self.r = args[0]

            def after(module, args):
                self.x = args[0]

            layer = self.lm.layers[-1]
            a = layer.post_attention_layernorm.register_forward_pre_hook(before)
            b = layer.mlp.down_proj.register_forward_pre_hook(after)
        try:
            for _, x, ix in examples:
                for ids, k in zip(x.split(96), ix.split(96)):
                    h = self.lm(ids, use_cache=False).last_hidden_state
                    idx = (torch.arange(len(ids), device=ids.device)[:, None], k)
                    context.append(h[idx].flatten(0, 1))
                    if record:
                        rx.append(
                            (self.r[idx].flatten(0, 1), self.x[idx].flatten(0, 1))
                        )
                        del self.r, self.x
        finally:
            if record:
                a.remove()
                b.remove()
        return torch.cat(context), tuple(torch.cat(t) for t in zip(*rx))

    @torch.no_grad()
    def directions(self, grads, rx):
        fisher = natural.Contexts.fisher(self, rx)
        gd = torch.stack([g[SINGLE].flatten() for g in grads])
        pre, meta = fisher.inverse(F.normalize(gd, dim=1))
        for j, g in enumerate(grads):
            for name, keys in self.groups.items():
                if name == "natural":
                    normed = {SINGLE: F.normalize(pre[j], dim=0).view_as(self.orig)}
                else:
                    norm = torch.stack([g[k].norm() for k in keys]).norm()
                    assert torch.isfinite(norm) and norm > 0
                    normed = {k: g[k].div_(norm) for k in keys}
                self.dirs[len(self.names)] = normed
                self.names.append(name + str(j))
        return meta

    @torch.no_grad()
    def calibration(self, cal, base):
        rows = []
        for j, g in self.score(cal, base, True):
            if j < 0:
                return torch.stack(rows), g
            rows.append(
                torch.stack(
                    [
                        torch.stack([(v * g[k]).sum() for k, v in d.items()])
                        .double()
                        .sum()
                        for d in self.dirs.values()
                    ]
                )
            )
            del g

    @torch.no_grad()
    def set(self, coeff):
        values = coeff.tolist()
        for k, p in self.named.items():
            p.copy_(self.base[k])
        for i, x in enumerate(values):
            if x != 0.0:
                for k, v in self.dirs[i].items():
                    self.named[k].add_(v, alpha=x)

    @torch.no_grad()
    def metric(self, examples, h0, J):
        # Estimate the hidden-state derivatives by centered differences. Include the direct
        # contribution from the tied readout and all cross terms in the categorical Fisher.
        deriv = []
        for j, vec in self.dirs.items():
            step = min(0.02, 0.025 / max(1e-6, float(J[:, j].norm())))
            for sign in (1, -1):
                for k, v in vec.items():
                    self.named[k].copy_(self.base[k]).add_(v, alpha=step * sign)
                cur = self.states(examples)[0]
                if sign > 0:
                    pos = cur
            deriv.append((pos - cur) / (2 * step))
            for k in vec:
                self.named[k].copy_(self.base[k])
        dh = torch.stack(deriv)
        hess = J.new_zeros((len(dh), len(dh)))
        for sl in range(0, len(h0), 64):
            x = h0[sl : sl + 64]
            prob = (x @ self.e.T).softmax(-1)
            t = dh[:, sl : sl + 64] @ self.e.T
            for j, d in self.dirs.items():
                if EMBED in d:
                    t[j].addmm_(x, d[EMBED].T)
            hess += projected_fisher(prob, t) * len(x) / len(h0)
            del t, prob
        return (hess + hess.T) / 2

    @torch.no_grad()
    def drift(self, h0, h):
        rows = []
        for x, y in zip(h0.split(256), h.split(256)):
            a = x @ self.embedding.T
            b = y @ self.e.T
            p = a.softmax(1)
            lr = b.log_softmax(1) - a.log_softmax(1)
            gain = lr.expm1()
            kl = (p * (gain - lr)).sum(1)
            tv = 0.5 * (p * gain.abs()).sum(1)
            rows.append(torch.stack((kl, tv), 1))
        return torch.cat(rows)

    @torch.no_grad()
    def describe(self):
        out = {}
        for k, p in self.named.items():
            a = self.base[k]
            out[k] = torch.stack(
                [a.square().sum(), (p - a).square().sum(), (p != a).sum().float()]
            )
        stats = torch.stack(list(out.values())).cpu().tolist()
        return {k: [p.numel(), *s] for (k, p), s in zip(self.named.items(), stats)}


def basis(hess, jac, indices):
    h = hess[indices][:, indices]
    j = jac[:, indices]
    # Diagonal damping is relative to each block's own local KL cost.
    H = h + torch.diag(h.diag().clamp_min(1e-10) * 0.025 + 1e-9)
    zero = h.new_zeros(len(indices))
    ident = torch.eye(len(j), device=j.device, dtype=j.dtype)
    small = torch.stack(
        [exact.constrained_step(H, zero, j, r)[0] for r in ident], dim=1
    )
    full = jac.T.new_zeros((len(hess), len(j)))
    full[indices] = small
    torch.testing.assert_close(jac @ full, ident, rtol=1e-6, atol=1e-6)
    return full


def refine(model, arm, basis, base, cal, old, train, h0):
    want = base.new_tensor([math.log(10), 0, 0])
    inv = torch.eye(len(want), device=want.device, dtype=want.dtype)
    before = want * 0
    last = -want
    c = want.clone()
    history = []
    best = float("inf")
    for trial in range(8):
        coeff = basis @ c
        model.set(coeff)
        val, info = rate_info(old, model.scores(cal, base), base)
        e = val - want
        err = float(e.norm())
        if not math.isfinite(err):
            c = (before + c) / 2
            continue
        cur = model.states(train)[0]
        kl, tv = model.drift(h0, cur).mean(0).tolist()
        history.append(dict(c=c.tolist(), kl=kl, tv=tv, err=err, **info))
        log(
            arm,
            "iteration",
            trial,
            "multipliers",
            info["ratio"],
            "KL",
            kl,
            "ESS",
            info["ess"],
        )
        if err < best:
            best = err
            keep = coeff.clone()
        if err < 0.005:
            break
        dx, dy = c - before, e - last
        if err > max(0.03, float(last.norm()) * 1.1):
            c = before + 0.5 * dx
            continue
        inv = inv + torch.outer(dx - inv @ dy, dy) / dy.square().sum().clamp_min(1e-24)
        before, last = c, e
        c = c - (inv @ e).clamp(-0.8, 0.8)
    assert best < 0.15, history
    model.set(keep)
    return keep, dict(
        history=history, coeff=keep.tolist(), parameter_stats=model.describe()
    )


@torch.no_grad()
def generate(model, prompt, n, seed, bs=384):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    result = []
    p = torch.tensor(prompt, device="cuda", dtype=torch.long)
    for i in range(0, n, bs):
        m = min(bs, n - i)
        x = p.expand(m, -1)
        cache = None
        done = torch.zeros(m, device="cuda", dtype=torch.bool)
        y = torch.full((m, 50), -1, dtype=torch.long, device="cuda")
        for t in range(50):
            h = model.lm(x, past_key_values=cache, use_cache=True)
            cache = h.past_key_values
            logits = h.last_hidden_state[:, -1] @ model.e.T
            u = torch.empty_like(logits).exponential_(generator=rng).log_()
            a = logits.sub_(u).argmax(-1)
            y[:, t] = torch.where(done, -1, a)
            done |= (a == STOP[0]) | (a == STOP[1])
            x = a[:, None]
            del h, u, logits
        result.append(y.int().cpu())
        del cache
    return torch.cat(result).numpy()


def archive(**kwargs):
    buf = io.BytesIO()
    np.savez_compressed(buf, **kwargs)
    return buf.getvalue()


def emit_json(value):
    return json.dumps(value, allow_nan=False, indent=2).encode()


def pack(old, new):
    a = old.detach().cpu().contiguous().numpy().view(np.uint32)
    b = new.detach().cpu().contiguous().numpy().view(np.uint32)
    words = (b - a).ravel()
    return zlib.compress(words.view(np.uint8).reshape(-1, 4).T.copy().tobytes(), 1)


def unpack(old, blob):
    a = old.detach().cpu().contiguous().numpy().view(np.uint32)
    words = (
        np.frombuffer(zlib.decompress(blob), dtype=np.uint8)
        .reshape(4, -1)
        .T.copy()
        .reshape(-1)
        .view(np.uint32)
    )
    assert words.size == a.size
    return torch.from_numpy((a + words.reshape(a.shape)).view(np.float32))


def export(model):
    manifest = {}
    idx = 0
    buf = bytearray()
    for k, p in model.named.items():
        a = model.base[k]
        hashes = [digest(a), digest(p)]
        chunks = []
        for x, y in zip(a.flatten().split(8_000_000), p.flatten().split(8_000_000)):
            raw = pack(x, y)
            if len(buf) + len(raw) > 48_000_000:
                yield "delta-%03d.bin" % idx, bytes(buf)
                idx += 1
                buf.clear()
            chunks.append([idx, len(buf), len(raw), x.numel()])
            buf.extend(raw)
        manifest[k] = dict(hashes=hashes, parts=chunks, shape=list(a.shape))
    if buf:
        yield "delta-%03d.bin" % idx, bytes(buf)
    yield "weights.json", emit_json(manifest)


def run():
    from tokenizers import Tokenizer
    from safetensors.torch import save

    global START
    START = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    tok = Tokenizer.from_file(str(SOURCE / "qwen/tokenizer.json"))
    model = Model(edit.subject())
    log(
        "Text model",
        sum(p.numel() for p in model.named.values()),
        "parameters",
        len(model.named),
        "tensors",
    )
    banks, base, splits = read(tok)
    # Test full unpadded responses, including cached continuation at a real token.
    original = banks[FOCUS[0]]["fit0"]
    complete = original[(original >= 0).all(1)][:6]
    err = model.enable(batch(banks[FOCUS[0]]["prompt"], complete)[0])
    train = histories(banks, "fitctx")
    held = histories(banks, "predictctx")
    other = histories(banks, "audit")
    h0, rx = model.states(train, True)
    grads = [g for j, g in model.score(splits["grad"], base, True) if j >= 0]
    meta = model.directions(grads, rx)
    del grads, rx
    log("Directions", model.names, meta)
    jac, old = model.calibration(splits["cal"], base)
    log("Projected log-rate gradients", jac.tolist())
    H = model.metric(train, h0, jac)
    log("Projected Fisher diagonal", H.diag().tolist())
    summary = dict(
        seed=SEED,
        draws=DRAWS,
        arms=ARMS,
        prompts=FOCUS,
        labels=LABELS,
        base=base.tolist(),
        version=torch.__version__,
        device=torch.cuda.get_device_name(),
        max_error=err,
        groups=model.names,
        jac=jac.tolist(),
        metric=H.tolist(),
        cg=meta,
    )
    coeff = {"original": jac.new_zeros(len(H))}
    for name in ARMS[1:]:
        mask = [
            i
            for i, s in enumerate(model.names)
            if name == "whole" or s.startswith(("last", "natural"))
        ]
        B = basis(H, jac, mask)
        log(name, "quadratic cost", (B.T @ H @ B).tolist())
        coeff[name], summary[name] = refine(
            model, name, B, base, splits["cal"], old, train, h0
        )
        if name == "last":
            yield (
                "last.safetensors",
                save({SINGLE: model.named[SINGLE].detach().cpu().contiguous()}),
            )
        yield "fit-" + name + ".json", emit_json(summary)
    model.set(coeff["original"])
    old = model.scores(splits["forecast"], base)
    probes = held + other
    h0 = model.states(probes)[0]
    drift = {}
    for name in ARMS[1:]:
        model.set(coeff[name])
        _, info = rate_info(old, model.scores(splits["forecast"], base), base)
        summary[name]["forecast"] = info
        h = model.states(probes)[0]
        drift[name] = model.drift(h0, h).cpu().numpy()
        log(
            name,
            "frozen prediction",
            info,
            "drift",
            drift[name][:8192].mean(0),
            drift[name][8192:].mean(0),
        )
    yield "forecast.json", emit_json(summary)
    yield (
        "drift.npz",
        archive(**drift, pids=[p for p, x, _ in probes for _ in range(len(x))]),
    )
    # Save exact recoverable float32 changes, then generate from that same frozen edit.
    yield from export(model)
    log("Exported whole model delta")
    torch.cuda.empty_cache()
    order = [BEHAVIORS.index(k) for k in LABELS]
    for i, pid in enumerate(FOCUS):
        prompt = banks[pid]["prompt"]
        seed = SEED + 100 + i
        for name in ARMS:
            model.set(coeff[name])
            y = generate(model, prompt, DRAWS, seed)
            batch(prompt, y)
            labels = classify(tok, y.tolist())[:, order]
            log(pid, name, labels.sum(0).tolist())
            yield (
                pid + "-" + name + ".npz",
                archive(prompt=prompt, seed=seed, draws=y, labels=labels),
            )
