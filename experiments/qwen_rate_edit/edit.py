"""One constrained Qwen update from inverse proposals, followed by a frozen replay."""

from pathlib import Path
import gc
import hashlib
import io
import json
import time

import numpy as np
import torch
from torch.nn import functional as F
from experiments.posteriorbench_gap.multiprompt import (
    PromptEstimator,
    corpus,
    checked_material,
)

SOURCE = Path("/data")
ROOT = Path("/results/prefix-prism/posteriorbench-gap/qwen-15-w1024-mirror")
ENTER = 264
NEXT = (31838, 15352, 4145)  # structured, comprehensive, simple
SEED = 151225
DRAWS = 1024
DEVICE = "cuda"


def sha(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def read_mirror():
    released = SOURCE / "mirror"
    if released.exists():
        from experiments.posteriorbench_gap.checkpoint import snapshot

        snap = snapshot(released)
        prompts = snap["prompts"]
        digests = checked_material(SOURCE, prompts)
        banks = {p: corpus(SOURCE, p) for p in prompts}
        model = PromptEstimator.from_snapshot(snap, prompts[0], DEVICE).requires_grad_(
            False
        )
        manifest = dict(
            run=ROOT.name,
            step=snap["step"],
            settings=snap["settings"],
            subject_digests=digests,
            mirror_config=snap["config"],
            release_files=snap["files"],
        )
        return model, banks, manifest

    marker = json.loads((ROOT / "cursor.json").read_text())
    assert marker["slot"] in ("a", "b")
    path = ROOT / (marker["slot"] + ".pt")
    assert path.stat().st_size == marker["size"]
    print("Loading read-only snapshot", marker, flush=True)
    raw = torch.load(path, weights_only=True, map_location="cpu")
    snap = raw["best_snapshot"]
    assert marker["step"] == raw["step"] and marker["best"] == snap["step"]
    assert (
        snap["step"] == min(raw["history"], key=lambda x: x["dev_output_nats"])["step"]
    )
    prompts = snap["prompts"]
    assert raw["digests"] == checked_material(SOURCE, prompts)
    assert len(prompts) == 15 and snap["config"]["width"] == 1024
    banks = {p: corpus(SOURCE, p) for p in prompts}
    for prompt, bank in banks.items():
        assert torch.equal(raw["assignments"][prompt]["train"], bank["splits"]["train"])
    model = PromptEstimator.from_snapshot(snap, prompts[0], DEVICE).requires_grad_(
        False
    )
    assert sum(p.numel() for p in model.parameters()) == 820978661
    manifest = dict(
        run=ROOT.name,
        cursor=marker,
        step=snap["step"],
        settings=snap["settings"],
        subject_digests=raw["digests"],
        mirror_config=snap["config"],
    )
    print("Restored", snap["step"], flush=True)
    return model, banks, manifest


@torch.no_grad()
def inverse(model, pairs, event):
    # Both input factors condition on the event alone and preceding input tokens.
    # No peer histories or tape. Restrict the joint to the observed training support.
    ids = torch.zeros((len(pairs), 50), dtype=torch.long, device=DEVICE)
    ids[:, :2] = pairs
    ids[:, 2:4] = torch.tensor([ENTER, event], device=DEVICE)
    hidden = torch.ones_like(ids, dtype=torch.bool)
    hidden[:, 2:4] = False
    lp = torch.zeros(len(ids), device=DEVICE, dtype=torch.float64)
    for j in range(2):
        for start in range(0, len(ids), 64):
            ix = slice(start, start + 64)
            states = model(ids[ix], hidden[ix])[:, j]
            lp[ix] += model.head.logp(states, ids[ix, j]).double()
        hidden[:, j] = False
    return lp


@torch.no_grad()
def make_proposals(model, banks):
    rows = {}
    qlog, priors = [], []
    for i, (pid, bank) in enumerate(banks.items()):
        model.active = i
        train = bank["tokens"][bank["splits"]["train"][:, 1], :2]
        pairs, count = torch.unique(train, dim=0, return_counts=True)
        pairs = pairs.to(DEVICE)
        rows[pid] = pairs
        priors.append(count.to(DEVICE).double() / len(train) / len(banks))
        forward = model.log_rates(
            torch.tensor([[ENTER, k] for k in NEXT[:2]], device=DEVICE)
        )[:, -1]
        backward = torch.stack([inverse(model, pairs, k) for k in NEXT[:2]], 1)
        qlog.append(forward + backward.log_softmax(0))
    d = torch.cat(priors)
    q = 0.85 * torch.cat(qlog).softmax(0) + 0.15 * d[:, None]
    assert torch.allclose(q.sum(0), torch.ones_like(q[0])) and (q > 0).all()
    g = torch.Generator().manual_seed(SEED)
    draws = torch.multinomial(q.T.cpu(), DRAWS, True, generator=g)
    multiplicities = torch.stack([a.bincount(minlength=len(d)) for a in draws], 1).to(
        DEVICE
    )
    return rows, d, q, multiplicities


def subject(source=SOURCE, device=DEVICE):
    from safetensors import safe_open
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    material = source / "qwen"
    doc = json.loads((material / "config.json").read_text())
    assert doc["tie_word_embeddings"]
    cfg = Qwen3_5TextConfig.from_dict(doc["text_config"])
    cfg._attn_implementation = "sdpa"
    lm = Qwen3_5TextModel(cfg)
    with safe_open(
        str(material / "model.safetensors-00001-of-00001.safetensors"),
        framework="pt",
        device="cpu",
    ) as f:
        lm.load_state_dict(
            {k: f.get_tensor("model.language_model." + k) for k in lm.state_dict()},
            strict=True,
            assign=True,
        )
    return lm.eval().requires_grad_(False).to(device)


class Replay:
    """Cache exactly the two inputs to the final pointwise residual update."""

    def __init__(self, lm):
        self.lm = lm
        last = lm.layers[-1]
        self.orig = last.mlp.down_proj.weight.float()
        self.embedding = lm.embed_tokens.weight.float()
        self.hooks = [
            last.post_attention_layernorm.register_forward_pre_hook(
                self.capture("residual")
            ),
            last.mlp.down_proj.register_forward_pre_hook(self.capture("features")),
        ]

    def capture(self, key):
        def hook(module, args):
            setattr(self, key, args[0][:, -4:].contiguous())

        return hook

    @torch.no_grad()
    def states(self, prompt, pairs):
        prefix = torch.tensor(prompt, device=DEVICE).expand(len(pairs), -1)
        ids = torch.cat([prefix, pairs, torch.full_like(pairs[:, :1], ENTER)], 1)
        self.lm(ids, use_cache=False)
        return self.residual, self.features

    def score(self, states, weight, pairs=None):
        # Last projection and log-softmax in FP32 on both sides of the edit.
        residual, features = states
        h = self.lm.norm(residual.float() + F.linear(features.float(), weight))
        logits = h @ self.embedding.T
        target = logits[:, -2, ENTER] - logits[:, -2].logsumexp(-1)
        second = logits[:, -1, list(NEXT)] - logits[:, -1].logsumexp(-1, keepdim=True)
        result = torch.cat([target[:, None] + second, target[:, None]], 1)
        if pairs is not None:
            prior = (
                logits[:, :2].gather(-1, pairs.unsqueeze(-1)).squeeze(-1)
                - logits[:, :2].logsumexp(-1)
            ).sum(1)
            result = torch.cat([result, prior[:, None]], 1)
        return result.double()

    @torch.no_grad()
    def verify(self, prompt, pairs, test_weight):
        # Compare cached layer replay with the actual edited end-to-end text model.
        last = self.lm.layers[-1].mlp.down_proj
        ids = torch.cat(
            [
                torch.tensor(prompt, device=DEVICE).expand(len(pairs), -1),
                pairs,
                torch.full_like(pairs[:, :1], ENTER),
            ],
            1,
        )
        states = self.states(prompt, pairs)
        errors = []
        for w in (self.orig, test_weight):
            expected = self.score(states, w, pairs)

            def replace(module, inputs, output):
                return F.linear(inputs[0].float(), w)

            handle = last.register_forward_hook(replace)
            try:
                logits = (
                    self.lm(ids, use_cache=False).last_hidden_state[:, -4:]
                    @ self.embedding.T
                )
            finally:
                handle.remove()
            logp = logits.log_softmax(-1)
            first = logp[:, 2, ENTER]
            prefix = logp[:, :2].gather(-1, pairs.unsqueeze(-1)).squeeze(-1).sum(1)
            actual = torch.cat(
                [
                    first[:, None] + logp[:, 3, list(NEXT)],
                    first[:, None],
                    prefix[:, None],
                ],
                1,
            )
            err = float((actual - expected).abs().max())
            assert err < 0.0003, err
            errors.append(err)
        return errors


def train_step(replay, banks, proposal):
    rows, d, q, draws = proposal
    n = len(d)
    cached = []
    for pid, pairs in rows.items():
        for block in pairs.split(96):
            cached.append(
                [
                    t[:, -2:].contiguous()
                    for t in replay.states(banks[pid]["meta"]["prompt"], block)
                ]
            )
    states = [torch.cat(xs) for xs in zip(*cached)]

    def batch(i):
        return [x[i : i + 64] for x in states]

    @torch.no_grad()
    def scores(w):
        return torch.cat([replay.score(batch(i), w) for i in range(0, n, 64)])

    w = replay.orig
    lp = scores(w)
    target = d[:, None] * lp[:, :2].exp()
    iw = target / q
    alpha = (draws * iw) / (draws * iw).sum(0)
    exact = target / target.sum(0)

    def gradient(mass):
        leaf = w.detach().requires_grad_()
        for i in range(0, n, 64):
            if not bool(mass[i : i + 64].any()):
                continue
            local = replay.score(batch(i), leaf)[:, :2]
            (local * mass[i : i + 64]).sum().backward()
        return leaf.grad

    def each(mass):
        return torch.stack(
            [gradient(mass * mask) for mask in torch.eye(2, device=DEVICE)]
        )

    grad = each(alpha)
    flat = grad.flatten(1).double()
    desired = torch.tensor([0.6, -0.6], device=DEVICE, dtype=torch.float64)
    coeff = torch.linalg.solve(flat @ flat.T, desired)
    delta = (coeff @ flat).reshape_as(w).float()
    delta *= torch.clamp(0.02 * w.norm() / delta.norm(), max=1.0)
    # The step is now frozen. Enumeration is a diagnostic only.
    ref = each(exact).flatten(1).double()

    def rates(a):
        return (d @ a.exp()).tolist()

    diagnostics = dict(
        seed=SEED,
        samples_per_target=DRAWS,
        pairs=n,
        observed_pairs=int(draws.sum(1).count_nonzero()),
        train_before=rates(lp),
        train_after=rates(scores(w + delta)),
        cosine_to_full_train_gradient=F.cosine_similarity(flat, ref).tolist(),
        proposal_relative_variance=((exact.square() / q).sum(0) - 1).tolist(),
        prior_relative_variance=((exact.square() / d[:, None]).sum(0) - 1).tolist(),
        ess=((draws * iw).sum(0).square() / (draws * iw.square()).sum(0)).tolist(),
        relative_update_norm=float(delta.norm() / w.norm()),
        predicted_log_change=(flat @ delta.flatten().double()).tolist(),
    )
    pid = next(iter(rows))
    diagnostics["replay_max_error"] = replay.verify(
        banks[pid]["meta"]["prompt"], rows[pid][:8], w + delta
    )
    print("Frozen edit", diagnostics, flush=True)
    return delta, diagnostics


@torch.no_grad()
def evaluate(replay, banks, delta):
    results, arrays = {}, {}
    start = time.monotonic()
    weights = [replay.orig, replay.orig + delta]
    for pid, bank in banks.items():
        with np.load(SOURCE / "panel" / (pid + ".npz")) as panel:
            pairs = torch.tensor(panel["pairs"], dtype=torch.long, device=DEVICE)
            count = panel["count"].astype(np.float64)
            hits = panel["hits"].sum(0)
        prompt = bank["meta"]["prompt"]
        logs = []
        for block in pairs.split(192):
            states = replay.states(prompt, block)
            logs.append(
                torch.stack([replay.score(states, w, block) for w in weights], 1)
            )
        array = torch.cat(logs).cpu().numpy()
        assert np.isfinite(array).all()
        arrays[pid] = array.astype(np.float32)
        prob = np.exp(array)
        # Rows are iid draws of the hidden pair from the retained reference law.
        # Summing over all distinct pairs includes their original multiplicities.
        joint = prob[:, :, :4]
        change = joint[:, 1] - joint[:, 0]
        n = int(count.sum())
        rate = np.einsum("n,nij->ij", count / n, joint)
        variance = (count @ ((change - (rate[1] - rate[0])) ** 2)) / (n - 1)
        native_mass = prob[:, :, 4]
        # Additional calculation letting the first two token probabilities change.
        # Only terms on enumerated support, with omitted mass tracked separately.
        partial = np.einsum("ni,nij->ij", native_mass, joint)
        results[pid] = dict(
            n=n,
            pairs=len(pairs),
            hits=hits.tolist(),
            before=rate[0].tolist(),
            after=rate[1].tolist(),
            paired_se=np.sqrt(variance / n).tolist(),
            model_weighted=partial.tolist(),
            mass=native_mass.sum(0).tolist(),
        )
        print(
            pid,
            "pairs",
            len(pairs),
            "rates",
            rate[:, :2].tolist(),
            "seconds",
            round(time.monotonic() - start),
            flush=True,
        )
    assert sum(p["n"] for p in results.values()) == 20888773
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return results, buffer.getvalue()


def run():
    from safetensors.torch import save

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    model, banks, manifest = read_mirror()
    proposal = make_proposals(model, banks)
    print("Inverse proposals ready", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    replay = Replay(subject())
    delta, manifest["training"] = train_step(replay, banks, proposal)
    manifest["original_fp32_sha256"] = sha(replay.orig)
    manifest["edited_fp32_sha256"] = sha(replay.orig + delta)
    manifest["targets"] = [[ENTER, k] for k in NEXT] + [[ENTER]]
    manifest["key"] = "model.language_model.layers.23.mlp.down_proj.weight"
    manifest["replay"], scores = evaluate(replay, banks, delta)
    patch = save(
        {manifest["key"]: (replay.orig + delta).detach().contiguous().cpu()},
        metadata={
            "type": "replacement",
            "original_fp32_sha256": manifest["original_fp32_sha256"],
        },
    )
    return json.dumps(manifest, allow_nan=False, indent=2), patch, scores
