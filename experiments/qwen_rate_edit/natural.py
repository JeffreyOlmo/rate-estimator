"""Match the old training rate changes and measure off-target Qwen drift."""

import io
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.qwen_rate_edit import edit, rare

SEED = 151260
CASES = rare.CASES + [
    (
        "common",
        None,
        [264],
        [31838, 15352, 4145],
        [" a structured", " a comprehensive", " a simple"],
    )
]
KEY = "model.language_model.layers.23.mlp.down_proj.weight"
ARM = ["base", "archived", "plain", "protected", "natural"]


def response_score(residual, gain, eps, rows):
    """Jacobian of selected tied logits wrt the vector before Qwen's final RMSNorm."""
    inv = (residual.square().mean(-1, keepdim=True) + eps).rsqrt()
    z = (residual * inv)[:, None, :]
    u = rows * gain
    return inv[:, None, :] * (u - z * (z * u).mean(-1, keepdim=True))


class Fisher:
    """Conditional categorical Fisher with unbiased sample covariance at each context."""

    def __init__(self, features, scores):
        self.x = features
        self.b = scores - scores.mean(1, keepdim=True)
        self.scale = 1 / (len(features) * (self.b.size(1) - 1))
        self.shape = (self.b.size(2), features.size(1))

    def apply(self, directions):
        # d logit = (d logit/d residual)^T @ dW @ down_proj_input
        v = directions.reshape(-1, *self.shape)
        z = (self.x @ v.flatten(0, 1).T).reshape(len(self.x), len(v), -1)
        dual = torch.bmm(self.b, z.transpose(1, 2))
        back = torch.bmm(dual.transpose(1, 2), self.b).reshape(len(self.x), -1)
        return (back.T @ self.x).reshape_as(directions) * self.scale

    def inverse(self, g, steps=128):
        # Solve all four systems concurrently. Use a fixed fraction of the
        # largest estimated eigenvalue for ridge damping, without test tuning.
        v = g[:1].clone()
        for _ in range(16):
            v = F.normalize(self.apply(v), dim=1)
        ridge = 0.001 * (v * self.apply(v)).sum()
        assert float(ridge) > 0

        def mv(a):
            return self.apply(a) + ridge * a

        result = torch.zeros_like(g)
        r = g.clone()
        p = r.clone()

        def square(t):
            return t.square().sum(1, keepdim=True)

        rr = square(r)
        for it in range(steps):
            h = mv(p)
            step = rr / (h * p).sum(1, keepdim=True).clamp_min(1e-32)
            result.add_(step * p)
            r = r - h * step
            nxt = square(r)
            p = r + p * (nxt / rr.clamp_min(1e-32))
            rr = nxt
            if it % 8 == 7 and float(rr.max()) < 1.0e-12:
                break
        err = square(mv(result) - g).sqrt().flatten()
        if not torch.isfinite(err).all() or float(err.max()) > 0.01:
            raise ArithmeticError(f"CG residual {err.tolist()}")
        return result, dict(ridge=float(ridge), steps=it + 1, residuals=err.tolist())


class Contexts(rare.Contrast):
    index = None

    def capture(self, key):
        def hook(module, args):
            x = args[0]
            if self.index is None:
                chosen = x[:, -4:]
            else:
                chosen = x[torch.arange(len(x), device=x.device), self.index]
            setattr(self, key, chosen.contiguous())

        return hook

    @torch.no_grad()
    def examples(self, banks, split, n):
        # Half of positions are near the intervention and half later in the response.
        rng = np.random.default_rng(SEED + (split == "test"))
        samples = []
        for bank in banks.values():
            pos = bank["splits"][split][:, 1]
            selected = bank["tokens"][pos[rng.choice(len(pos), n, replace=False)]]
            context = torch.tensor(bank["meta"]["prompt"]).expand(n, -1)
            cuts = np.r_[rng.integers(2, 5, n // 2), rng.integers(5, 50, n - n // 2)]
            for i in range(0, n, 48):
                sl = slice(i, i + 48)
                self.index = torch.as_tensor(
                    cuts[sl] + context.shape[1] - 1, device=self.orig.device
                )
                self.lm(
                    torch.cat([context[sl], selected[sl]], 1).to(self.orig.device),
                    use_cache=False,
                )
                samples.append((self.residual, self.features))
        self.index = None
        return tuple(torch.cat(items).float() for items in zip(*samples))

    @torch.no_grad()
    def fisher(self, states):
        residual, features = states
        u = residual + F.linear(features, self.orig)
        norm = self.lm.norm
        scores = []
        for block in u.split(128):
            logits = norm(block) @ self.embedding.T
            tokens = torch.multinomial(logits.softmax(-1), 32, replacement=True)
            scores.append(
                response_score(
                    block, 1 + norm.weight.float(), norm.eps, self.embedding[tokens]
                )
            )
        return Fisher(features, torch.cat(scores))

    @torch.no_grad()
    def check_drift(self, states, weights):
        """Per-history KL(base || edit) and TV over the full vocabulary."""
        residual, features = states
        results = []
        for i in range(0, len(features), 128):
            r = residual[i : i + 128]
            f = features[i : i + 128]
            h = self.lm.norm(r + F.linear(f, weights[0]))
            p = (h @ self.embedding.T).softmax(-1)
            metrics = []
            for w in weights[1:]:
                h1 = self.lm.norm(r + F.linear(f, w))
                diff = (h1 - h) @ self.embedding.T
                # Stable KL for small updates. Sum p*(exp(log ratio)-1-log ratio).
                change = torch.log1p((p * diff.expm1()).sum(-1, keepdim=True))
                log_ratio = diff - change
                gain = log_ratio.expm1()
                kl = (p * (gain - log_ratio)).sum(-1)
                tv = (p * gain.abs()).sum(-1) * 0.5
                metrics.append(torch.stack([kl, tv], 1))
            results.append(torch.stack(metrics, 1))
        return torch.cat(results).cpu().numpy()


def train_inputs(model, banks):
    parts = []
    for bank in banks.values():
        x = bank["tokens"][bank["splits"]["train"][:, 1], :2]
        pairs, counts = x.unique(dim=0, return_counts=True)
        for f, k in zip(pairs.split(96), counts.split(96)):
            ids = model.inputs(bank["meta"]["prompt"], f.to(model.orig.device))
            parts.append(
                (
                    *model.features_for(ids),
                    k.double().to(model.orig.device) / len(x) / len(banks),
                )
            )
    return tuple(torch.cat(t, 0) for t in zip(*parts))


def integrate(model, states, w, grad=False):
    """All event factors use the normalized subject. Gradients sum over the exact input law."""
    r, x, d = states
    leaf = w.detach().requires_grad_(grad)
    total = d.new_zeros(4)
    if grad:
        jac = w.new_zeros(4, w.numel())
    for i in range(0, len(d), 96):
        sl = slice(i, i + 96)
        lp = model.logp((r[sl], x[sl]), leaf)
        value = d[sl] @ lp.exp()
        total += value.detach()
        if grad:
            for j in range(4):
                (part,) = torch.autograd.grad(value[j], leaf, retain_graph=j < 3)
                jac[j] += part.flatten()
    if grad:
        return total, jac / total.float()[:, None]
    return total


def solve_edit(model, states, base, g, dual, target):
    # Directions are fixed at the original subject. Adjust the small coefficient
    # vector only, using the actual nonlinear training rates and a Broyden solve.
    k = len(dual)
    gram = g[:k].double() @ dual.double().T
    ident = torch.eye(k, device=g.device, dtype=torch.float64)
    basis = (torch.linalg.solve(gram.T, ident) @ dual.double()).float()
    assert float((g[:k].double() @ basis.double().T - ident).abs().max()) < 0.001
    wanted = target[:k]
    inverse = ident.clone()
    coeff = wanted.clone()
    history = []
    best = float("inf")
    previous = last = None
    for _ in range(10):
        w = model.orig + (coeff.float() @ basis).view_as(model.orig)
        rates = integrate(model, states, w)
        error = (rates[:k] / base[:k]).log() - wanted
        deviation = float(error.abs().max())
        history.append(deviation)
        if deviation < best:
            best = deviation
            record = (w, rates)
        if deviation < 0.0001:
            break
        if len(history) > 1:
            dx = coeff - previous
            dy = error - last
            inverse = inverse + torch.outer(
                dx - inverse @ dy, dy
            ) / dy.square().sum().clamp_min(1e-16)
        previous, last = coeff, error
        coeff = coeff - (inverse @ error).clamp(-0.5, 0.5)
    w, rates = record
    assert best < 0.003, (history, target, rates)
    assert (w - model.orig).norm() / model.orig.norm() < 0.02
    return w, rates, history


def fit(model, banks, metric, old):
    states = train_inputs(model, banks)
    base, jac = integrate(model, states, model.orig, True)
    g = F.normalize(jac, dim=1)
    natural, info = metric.inverse(g)
    oldrate = integrate(model, states, old)
    target = (oldrate / base).log()
    target[2:] = 0
    weights = [model.orig, old]
    allrates = [base, oldrate]
    logs = []
    for dual in (g[:2], g, natural):
        w, rates, hist = solve_edit(model, states, base, jac, dual, target)
        weights.append(w)
        allrates.append(rates)
        logs.append(hist)
    return weights, dict(
        cg=info,
        training=torch.stack(allrates).tolist(),
        errors=logs,
        norm=[float((w - model.orig).norm() / model.orig.norm()) for w in weights],
    )


@torch.no_grad()
def panel(model, banks, weights):
    """Full marginal distribution over the next token after the shared prefix."""
    vocab = len(model.embedding)
    sums = model.orig.new_zeros((len(weights), vocab), dtype=torch.float64)
    totals = {}
    n = 0
    start = time.monotonic()
    for pid, bank in banks.items():
        with np.load(edit.SOURCE / "panel" / (pid + ".npz")) as f:
            pairs = torch.tensor(f["pairs"], device=model.orig.device, dtype=torch.long)
            counts = torch.tensor(
                f["count"], device=model.orig.device, dtype=torch.float64
            )
        acc = torch.zeros_like(sums)
        for x, d in zip(pairs.split(192), counts.split(192)):
            r, a = model.features_for(model.inputs(bank["meta"]["prompt"], x))
            for j, w in enumerate(weights):
                hidden = model.lm.norm(r.float() + F.linear(a.float(), w))
                lp = (hidden @ model.embedding.T).log_softmax(-1)
                pre = sum(lp[:, i, t] for i, t in enumerate(model.prefix))
                # Include all candidate final tokens. Marginalize with row frequencies.
                acc[j] += (d * pre.double().exp()).float() @ lp[:, -1].exp()
        sums += acc
        n += int(counts.sum())
        local = acc / counts.sum()
        totals[pid] = dict(
            n=int(counts.sum()),
            pairs=len(pairs),
            rates=torch.cat(
                [local[:, model.tails], local.sum(1, keepdim=True)], 1
            ).tolist(),
        )
        print("Replay", pid, len(pairs), round(time.monotonic() - start, 2), flush=True)
    marginal = sums / n
    rates = torch.cat([marginal[:, model.tails], marginal.sum(1, keepdim=True)], 1)
    return marginal.cpu().numpy(), dict(n=n, by_prompt=totals, rates=rates.tolist())


def run():
    from safetensors.torch import load_file, save

    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    info = json.loads((edit.SOURCE / "common.json").read_text())
    rare_metadata = json.loads((edit.SOURCE / "rare.json").read_text())
    prompts = info["settings"]["prompts"]
    assert edit.checked_material(edit.SOURCE, prompts) == info["subject_digests"]
    banks = {p: edit.corpus(edit.SOURCE, p) for p in prompts}
    model = Contexts(edit.subject())
    assert (
        edit.sha(model.orig)
        == info["original_fp32_sha256"]
        == rare_metadata["original_sha256"]
    )
    metric = model.fisher(model.examples(banks, "train", 192))
    test = model.examples(banks, "test", 128)
    print("Fisher ready", time.monotonic() - start, flush=True)
    for name, pid, prefix, tails, labels in CASES:
        model.prefix, model.tails = prefix, tails
        local = banks if not pid else {pid: banks[pid]}
        archive = load_file(edit.SOURCE / (name + ".safetensors"))[KEY]
        previous = (
            info["edited_fp32_sha256"]
            if not pid
            else rare_metadata["cases"][name]["edited_sha256"]
        )
        assert edit.sha(archive) == previous
        weights, fit_info = fit(model, local, metric, archive.to(model.orig.device))
        first = next(iter(local.values()))
        pair = first["tokens"][first["splits"]["train"][:6, 1], :2].cuda()
        check = model.check(model.inputs(first["meta"]["prompt"], pair), weights[-1])
        drift = model.check_drift(test, weights)
        assert np.isfinite(drift).all()
        print(
            name,
            "Fit",
            fit_info,
            "KL TV",
            drift.mean(0).tolist(),
            round(time.monotonic() - start),
            flush=True,
        )
        marginal, panel_info = panel(model, local, weights)
        meta = dict(
            case=name,
            prompt=pid,
            prefix=prefix,
            tails=tails,
            labels=labels,
            arms=ARM,
            seed=SEED,
            training=fit_info,
            heldout=panel_info,
            validation_max_log_error=check,
            prompts=prompts,
            original_sha256=info["original_fp32_sha256"],
            edited_sha256=edit.sha(weights[-1]),
            seconds=time.monotonic() - start,
        )
        print(
            name, "Final", panel_info["rates"], "seconds", meta["seconds"], flush=True
        )
        table = io.BytesIO()
        np.savez_compressed(table, marginal=marginal, drift=drift)
        yield (
            name,
            json.dumps(meta, indent=2, allow_nan=False),
            table.getvalue(),
            save({KEY: weights[-1].detach().contiguous().cpu()}),
        )
