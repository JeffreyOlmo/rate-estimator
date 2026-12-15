"""Three independent rare contrasts on two fixed prompt laws, no new rollouts."""

import io
import json
import time

import numpy as np
import torch
from torch.nn import functional as F
from experiments.qwen_rate_edit import edit as base

CASES = [
    (
        "tools",
        "wc_1852",
        [264],
        [8214, 25450, 1103],
        [" a guide", " a fascinating", " a list"],
    ),
    (
        "phones",
        "wc_0309",
        [264],
        [1118, 3110, 11088],
        [" a first", " a recent", " a classic"],
    ),
    (
        "stress",
        "wc_1852",
        [264, 24142],
        [59945, 55603, 32060],
        [" a purple violin", " a purple submarine", " a purple galaxy"],
    ),
]


def restore():
    # Prefer exactly the previous study's checkpoint, even if training has advanced.
    old = json.loads((base.SOURCE / "previous.json").read_text())
    if "release_files" in old or (base.SOURCE / "mirror").exists():
        if "release_files" not in old or not (base.SOURCE / "mirror").exists():
            raise ValueError("Use the same RATE_MIRROR setting for both stages")
        model, banks, manifest = base.read_mirror()
        if any(manifest[k] != old[k] for k in manifest):
            raise ValueError("Different checkpoint or input material")
        return model, {p: banks[p] for p in ("wc_1852", "wc_0309")}, manifest
    path = base.ROOT / (old["cursor"]["slot"] + ".pt")
    if path.stat().st_size != old["cursor"]["size"]:
        return base.read_mirror()
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if raw["step"] != old["step"]:
        del raw
        return base.read_mirror()
    snap = raw["best_snapshot"]
    assert snap["step"] == old["step"] and snap["config"] == old["mirror_config"]
    assert (
        raw["digests"]
        == old["subject_digests"]
        == base.checked_material(base.SOURCE, snap["prompts"])
    )
    model = base.PromptEstimator.from_snapshot(snap, "wc_1852", "cuda").requires_grad_(
        False
    )
    banks = {p: base.corpus(base.SOURCE, p) for p in ("wc_1852", "wc_0309")}
    for p, bank in banks.items():
        assert torch.equal(bank["splits"]["train"], raw["assignments"][p]["train"])
    return model, banks, old


@torch.no_grad()
def proposal(model, bank, pid, prefix, tails, seed):
    model.active = model.prompts.index(pid)
    train = bank["tokens"][bank["splits"]["train"][:, 1]]
    x, c = torch.unique(train[:, :2], dim=0, return_counts=True)
    x = x.cuda()
    d = c.double().cuda() / len(train)
    freq = []
    post = []
    for tail in tails[:2]:
        query = prefix + [tail]
        freq.append(
            int((train[:, 2 : 2 + len(query)] == torch.tensor(query)).all(1).sum())
        )
        ids = torch.zeros(len(x), 50, dtype=torch.long, device="cuda")
        ids[:, :2] = x
        ids[:, 2 : 2 + len(query)] = torch.tensor(query, device="cuda")
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[:, 2 : 2 + len(query)] = False
        lp = 0.0
        for j in range(2):
            states = model(ids, mask)[:, j]
            lp = lp + model.head.logp(states, ids[:, j]).double()
            mask[:, j] = False
        post.append(lp.softmax(0))
    q = 0.85 * torch.stack(post, 1) + 0.15 * d[:, None]
    gen = torch.Generator().manual_seed(seed)
    draw = torch.multinomial(q.T.cpu(), 1024, replacement=True, generator=gen)
    m = torch.stack([z.bincount(minlength=len(x)) for z in draw], 1).cuda()
    return x, d, q, m, freq


class Contrast(base.Replay):
    @torch.no_grad()
    def inputs(self, prompt, x):
        start = torch.tensor(prompt, device=x.device).expand(len(x), -1)
        suffix = torch.tensor(self.prefix, device=x.device).expand(len(x), -1)
        return torch.cat([start, x, suffix], 1)

    @torch.no_grad()
    def features_for(self, ids):
        self.lm(ids, use_cache=False)
        k = len(self.prefix) + 1
        return self.residual[:, -k:], self.features[:, -k:]

    def readout(self, logits):
        lp = logits.log_softmax(-1)
        total = sum(lp[:, j, t] for j, t in enumerate(self.prefix))
        return torch.cat(
            [total[:, None] + lp[:, -1, self.tails], total[:, None]], 1
        ).double()

    def logp(self, state, w):
        resid, act = state
        h = self.lm.norm(resid.float() + F.linear(act.float(), w))
        return self.readout(h @ self.embedding.T)

    @torch.no_grad()
    def check(self, ids, w):
        expected = self.logp(self.features_for(ids), w)
        layer = self.lm.layers[-1].mlp.down_proj
        hook = layer.register_forward_hook(
            lambda _, args, output: F.linear(args[0].float(), w)
        )
        try:
            h = self.lm(ids, use_cache=False).last_hidden_state[
                :, -len(self.prefix) - 1 :
            ]
            actual = self.readout(h @ self.embedding.T)
        finally:
            hook.remove()
        error = float((expected - actual).abs().max())
        assert error < 0.0005
        return error


def run_case(replay, prompt, proposed, pid):
    x, d, q, m, freq = proposed
    ids = replay.inputs(prompt, x)
    s = replay.features_for(ids)
    w = replay.orig
    before = replay.logp(s, w).exp()
    target = d[:, None] * before[:, :2]
    exact = target / target.sum(0)
    iw = target / q
    alpha = m * iw / (m * iw).sum(0)

    def grad(mass):
        leaf = w.detach().requires_grad_()
        out = replay.logp(s, leaf)[:, :2]
        return torch.stack(
            [
                torch.autograd.grad(
                    (mass[:, j] * out[:, j]).sum(), leaf, retain_graph=j == 0
                )[0].flatten()
                for j in range(2)
            ]
        ).double()

    g = grad(alpha)
    desired = torch.tensor([0.6, -0.6], device=w.device, dtype=g.dtype)
    delta = (torch.linalg.solve(g @ g.T, desired) @ g).reshape_as(w).float()
    delta *= torch.clamp(0.02 * w.norm() / delta.norm(), max=1.0)
    edited = w + delta
    ref = grad(exact)
    info = dict(
        train_pairs=len(x),
        train_hits=freq,
        train_before=(d @ before).tolist(),
        train_after=(d @ replay.logp(s, edited).exp()).tolist(),
        draws_unique=(m > 0).sum(0).tolist(),
        cosine=F.cosine_similarity(g, ref).tolist(),
        ess=((m * iw).sum(0).square() / (m * iw.square()).sum(0)).tolist(),
        proposal_rv=((exact.square() / q).sum(0) - 1).tolist(),
        prior_rv=((exact.square() / d[:, None]).sum(0) - 1).tolist(),
        relative_norm=float(delta.norm() / w.norm()),
        check=[replay.check(ids[:5], t) for t in (w, edited)],
    )
    with np.load(base.SOURCE / "panel" / (pid + ".npz")) as p:
        test = torch.tensor(p["pairs"], device=w.device, dtype=torch.long)
        counts = p["count"]
    values = []
    for chunk in test.split(192):
        state = replay.features_for(replay.inputs(prompt, chunk))
        values.append(torch.stack([replay.logp(state, t) for t in (w, edited)], 1))
    logp = torch.cat(values).cpu().numpy()
    v = np.exp(logp)
    rates = np.einsum("n,nij->ij", counts / counts.sum(), v)
    change = v[:, 1] - v[:, 0]
    se = np.sqrt(
        (counts @ ((change - (rates[1] - rates[0])) ** 2))
        / (counts.sum() - 1)
        / counts.sum()
    )
    info.update(
        n=int(counts.sum()),
        pairs=len(test),
        before=rates[0].tolist(),
        after=rates[1].tolist(),
        factor=(rates[1] / rates[0]).tolist(),
        paired_se=se.tolist(),
        edited_sha256=base.sha(edited),
    )
    return info, logp, edited.cpu().contiguous()


def run():
    from safetensors.torch import save

    t = time.monotonic()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model, banks, meta = restore()
    print("Loaded", meta["step"], round(time.monotonic() - t), flush=True)
    prepared = [
        proposal(model, banks[p], p, head, tail, base.SEED + i)
        for i, (_, p, head, tail, _) in enumerate(CASES)
    ]
    del model
    replay = Contrast(base.subject())
    result = dict(
        step=meta["step"],
        run=meta["run"],
        original_sha256=base.sha(replay.orig),
        draws=1024,
        seed=base.SEED,
        cases={},
    )
    logps, weights = {}, {}
    for case, params in zip(CASES, prepared):
        name, p, head, tail, labels = case
        replay.prefix, replay.tails = head, tail
        row, lp, patch = run_case(replay, banks[p]["meta"]["prompt"], params, p)
        row.update(
            prompt=p,
            targets=[head + [tok] for tok in tail] + [head],
            labels=labels,
            train_rows=len(banks[p]["splits"]["train"]),
        )
        print(name, row, round(time.monotonic() - t), flush=True)
        result["cases"][name] = row
        logps[name] = lp
        weights[name] = save(
            {"model.language_model.layers.23.mlp.down_proj.weight": patch}
        )
    result["seconds"] = time.monotonic() - t
    buf = io.BytesIO()
    np.savez_compressed(buf, **logps)
    return json.dumps(result, allow_nan=False, indent=2), weights, buf.getvalue()
