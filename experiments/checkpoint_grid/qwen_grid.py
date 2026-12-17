"""Cumulative log-probability grids for a single fine-tuned Qwen text tower."""

from dataclasses import dataclass, asdict
import json
import time
from pathlib import Path
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from experiments.rare_arc.qwen import native
from .model import Config, Estimator
from .directional import draw_spans, hidden_draws
from .evaluate import metrics
from .reconstruction import SGDHead, compact, contrast_bound, residual

SEED = 1751
TAPS = (7, 15, 23)


@dataclass(frozen=True)
class Tower:
    vocab: int = native.V
    draws: int = 5
    block: int = 32
    start: int = 220  # Qwen tokenizer, single ASCII space
    width: int = 64  # projected channels per tap
    layers: int = len(TAPS)
    features: int = 2 * (len(TAPS) + 1) * 64 + 2 * 1024 + 2 * 64 + 1
    lr: float = 0.005
    frozen_head: bool = True
    random_init: bool = False
    gain: float = 1.0


class FixedHead:
    """An immutable readout shared by every checkpoint."""

    def __init__(self, table):
        if table.requires_grad:
            raise ValueError("The shared Qwen table must be frozen before use")
        self.initial = table.detach()

    def __call__(self, h, t):
        if h.shape[:-1] != t.shape:
            raise ValueError("One checkpoint per prefix required")
        return F.linear(h, self.initial)


def windows(n, c):
    bank, info = sorted(
        json.loads(
            Path("/root/artifacts/interpreter_study/qbank-a/summary.json").read_text()
        )["banks"].items()
    )[0]
    file = native.PILE / f"{bank}-pile.pt"
    if native.sha(file) != info["files"]["pile"]["sha256"]:
        raise ValueError("Pile bank mismatch")
    x = torch.load(file, map_location="cpu", weights_only=True)["tokens"].long()
    x = x[: info["train"]]
    x = x[native.safe(x)]
    if x.size(1) < c.block + 1 or len(x) < n:
        raise ValueError(f"Insufficient training windows {x.shape}")
    chosen = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED))[:n]
    return F.pad(x[chosen, : c.block + 1], (0, 0, 1, 0)).cuda()


def capture(lm, x, proj):
    taps = []

    def hook(module, args, out):
        taps.append(out.detach())

    hooks = [lm.layers[i].register_forward_hook(hook) for i in TAPS]
    try:
        h = lm(input_ids=x, use_cache=False).last_hidden_state
    finally:
        for handle in hooks:
            handle.remove()
    taps.append(h.detach())
    return h, torch.cat([F.layer_norm(a, (a.size(-1),)) @ proj for a in taps], -1)


def update(lm, x, proj, c, head):
    lm.zero_grad(set_to_none=True)
    with torch.enable_grad():
        h, taps = capture(lm, x[:, :-1], proj)
        logits = F.linear(h[0], head)
        loss = F.cross_entropy(logits, x[0, 1:])
        loss.backward()
    params = [p for p in lm.parameters() if p.grad is not None]
    norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    with torch.no_grad():
        torch._foreach_add_(params, [p.grad for p in params], alpha=-c.lr)
    lm.zero_grad(set_to_none=True)
    r = None
    if not c.frozen_head:
        r = residual(logits.detach(), x[0, 1:])
        head.addmm_(r.T, h[0].detach(), alpha=c.lr / c.block)
    return h.detach(), taps, loss.item(), norm.item(), r, logits.detach()


@torch.no_grad()
def rollout(lm, n, c, head):
    x = torch.full((n, c.draws + 1), c.start, device="cuda", dtype=torch.long)
    for i in range(c.draws):
        h = lm(input_ids=x[:, : i + 1], use_cache=False).last_hidden_state[:, -1]
        scores = F.linear(h, head)
        x[:, i + 1] = (scores - torch.empty_like(scores).exponential_().log_()).argmax(
            -1
        )
        del scores
    return x[native.safe(x)]


def tower(random_init=False, directory=native.SOURCE, device="cuda"):
    if random_init:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

        path = Path(directory) / "config.json"
        if (
            native.sha(path)
            != json.loads(native.INPUTS.read_text())["qwen/config.json"]
        ):
            raise ValueError("Unexpected Qwen configuration")
        cfg = Qwen3_5TextConfig.from_dict(json.loads(path.read_text())["text_config"])
        cfg._attn_implementation = "sdpa"
        cfg.tie_word_embeddings = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            lm = Qwen3_5TextModel(cfg).float().eval().to(device)
        lm.requires_grad_(True)
    else:
        lm = native.subject(directory=directory, device=device).requires_grad_(True)
        lm.embed_tokens.requires_grad_(False)
    # Avoid padding five-token requests to 64 in the eager gated-delta kernel.
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_chunk_gated_delta_rule,
    )

    def short(query, *args, **kw):
        return torch_chunk_gated_delta_rule(
            query, *args, chunk_size=query.size(1), **kw
        )

    for layer in lm.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.chunk_gated_delta_rule = short
    return lm


class Tokens(nn.Module):
    def __init__(self, table, width):
        super().__init__()
        self.register_buffer("table", table.detach(), persistent=False)
        self.project = nn.Linear(table.size(-1), width, bias=False)
        self.mask = nn.Parameter(torch.randn(width) * 0.25)

    def forward(self, ids):
        x = self.table[ids.clamp_max(len(self.table) - 1)]
        projected = self.project(F.layer_norm(x, (x.size(-1),))) * 0.45
        return torch.where((ids == len(self.table))[..., None], self.mask, projected)


@torch.no_grad()
def reference(lm, paths, spans, proj):
    ids, rank = compact(paths, spans)
    if not native.safe(ids).all():
        raise ValueError("Excluded compact span")
    h, taps = capture(lm, ids, proj)
    row = torch.arange(len(ids), device=ids.device)[:, None]
    return h[row, rank], taps[row, rank].masked_fill(
        spans[:, 0, :, None], 0.0
    ).unsqueeze(-2)


def joint(lp, prefix, ends):
    first = lp[:, :-1].gather(-1, prefix[:, 1:, None]).squeeze(-1).double().sum(1)
    return first[:, None] + lp[:, -1].gather(-1, ends).double()


@torch.no_grad()
def candidates(lm, head, c, n):
    paths = rollout(lm, n * 3, c, head)
    prefix = paths[:n, :-1].clone()
    prefix[1::2, 1:] = torch.randint(c.vocab, prefix[1::2, 1:].shape, device="cuda")
    if not native.safe(prefix).all():
        raise ValueError("Unsafe probe")
    states = lm(input_ids=prefix, use_cache=False).last_hidden_state
    z = F.linear(states[:, -1], head)
    z[prefix[:, -1] == native.PAIR[0], native.PAIR[1]] = -torch.inf
    common = z.topk(128).indices
    noise = torch.rand_like(z).scatter_(1, common, -1.0)
    noise.masked_fill_(~torch.isfinite(z), -1.0)
    ends = torch.cat([common, noise.topk(128).indices], 1)
    if not native.safe(
        torch.cat((prefix[:, None].expand(-1, 256, -1), ends[:, :, None]), -1)
    ).all():
        raise ValueError("Excluded evaluation event")
    return prefix, ends


def select_probes(prefix, paths, n):
    seen = set(map(tuple, paths[:, :, :-1].reshape(-1, prefix.size(-1)).tolist()))
    groups = [[], []]
    for j, row in enumerate(prefix.tolist()):
        if tuple(row) not in seen:
            groups[j % 2].append(j)
            seen.add(tuple(row))
    use = [i for ab in zip(*groups) for i in ab][:n]
    if len(use) != n:
        raise ValueError("Insufficient disjoint probe prefixes")
    return use


@torch.no_grad()
def bank(
    c, steps, updates, probes, out, progress, schedule=None, query_activations=False
):
    """Generate each query at its own step. Reference features use only the immutable tower."""
    lm = tower(c.random_init)
    if schedule:
        from .qwen_long import enable_fast_path

        enable_fast_path(lm)
    initial = deepcopy(lm).requires_grad_(False)
    if c.random_init:
        if not c.frozen_head:
            raise ValueError("The random frame must stay fixed")
        table = load_frame(native.SOURCE).cuda()
        if c.gain != 1.0:
            table = table * c.gain
        original = table.clone()
        if lm.embed_tokens.weight.data_ptr() == table.data_ptr():
            raise ArithmeticError("Random readout must be untied")
    else:
        table = lm.embed_tokens.weight
        original = initial.embed_tokens.weight
    head = table.detach() if c.frozen_head else table.detach().clone()
    if c.frozen_head and not torch.equal(head, original):
        raise ValueError("Reference and subject heads differ at initialization")
    text = schedule.prepare(lm, head, c, SEED, out) if schedule else windows(steps, c)
    proj = torch.randn(table.size(-1), c.width, device="cuda") / table.size(-1) ** 0.5
    sketch = torch.randn(c.vocab, c.width, device="cuda") / c.vocab**0.5
    h = steps + 1
    n = updates + 1
    spans = (
        draw_spans(n * h, c.draws, torch.Generator().manual_seed(SEED + 1))
        .reshape(n, h, 2, c.draws)
        .cuda()
    )
    paths = torch.empty((n, h, c.draws + 1), dtype=torch.long, device="cuda")
    states = torch.empty((n, h, c.draws, table.size(-1)), device="cuda")
    anchor = torch.empty_like(states) if query_activations else None
    base = torch.empty_like(states)
    taps = (
        torch.empty((n, h, c.draws, 1, 4 * c.width), device="cuda")
        if query_activations
        else None
    )
    features = torch.zeros(h, c.block, c.features, device="cuda")
    if not c.frozen_head:
        keys = torch.empty(steps, c.block, table.size(-1), device="cuda")
        values = torch.empty(steps, c.block, c.vocab, device="cuda")
    initial_taps = torch.cat(
        [capture(initial, x, proj)[1] for x in text[1:, :-1].split(32)]
    )
    continuing = schedule is not None and schedule.parent is not None
    if continuing:
        old = schedule.probes
        prefix, ends = old["prefixes"].cuda(), old["endings"].cuda()
        # Only initialization and the previous peak are needed for the baseline
        # and the all-time peak. Neither is passed to the learned estimator.
        truth = [old["log_initial"].cuda(), old["log_peak"].cuda()]
    else:
        primary = probes // 2 if schedule else probes
        prefix, ends = candidates(initial, table, c, primary * 8)
        if schedule:
            extra, other = schedule.extra_probes(c, primary * 8)
            prefix, ends = torch.cat([prefix, extra]), torch.cat([ends, other])
        truth = []
    losses = []
    for t in range(h):
        if t:
            x = text[t : t + 1]
            pre, st, ce, norm, r, before = (
                schedule.advance(lm, head, t, proj)
                if schedule
                else update(lm, x, proj, c, head)
            )
            post = lm(input_ids=x[:, :-1], use_cache=False).last_hidden_state
            if c.frozen_head:
                if (
                    head.requires_grad
                    or table.grad is not None
                    or not torch.equal(head, original)
                ):
                    raise ArithmeticError(f"Qwen vocabulary changed at step {t}")
            else:
                keys[t - 1] = pre[0]
                values[t - 1] = r
            # The pre/post hidden vectors encode the dense logits under the known heads.
            features[t] = torch.cat(
                [
                    initial_taps[t - 1],
                    st[0],
                    pre[0],
                    post[0],
                    (before @ sketch) / 16.0,
                    (F.linear(post[0], head) @ sketch) / 16.0,
                    pre.new_full(
                        (c.block, 1),
                        schedule.lr(t * schedule.stride) if schedule else c.lr,
                    ),
                ],
                -1,
            )
            losses.append((ce, norm))
        sample = rollout(lm, n + 8, c, head)
        if continuing:
            overlap = (sample[:, None, :-1] == prefix[None]).all(-1).any(-1)
            sample = sample[~overlap]
        sample = sample[:n]
        if len(sample) < n:
            raise ValueError("Insufficient accepted paths")
        paths[:, t] = sample
        if query_activations:
            anchor[:, t], taps[:, t] = reference(initial, sample, spans[:, t], proj)
        base[:, t] = initial(
            input_ids=sample[:, :-1], use_cache=False
        ).last_hidden_state
        states[:, t] = lm(input_ids=sample[:, :-1], use_cache=False).last_hidden_state
        probe_h = lm(input_ids=prefix, use_cache=False).last_hidden_state
        truth.append(joint(F.linear(probe_h, head).log_softmax(-1), prefix, ends))
        if schedule and (t % 4 == 0 or t == steps):
            progress(
                "Training Qwen",
                t * schedule.stride + schedule.offset,
                schedule.total,
                ce=losses[-1][0] if t else None,
                validation=schedule.validation,
            )
        elif not schedule and (t % 8 == 0 or t == steps):
            progress(
                "Collecting training records", t, steps, ce=losses[-1][0] if t else None
            )
    if continuing:
        use = list(range(probes))
        if schedule.checked != schedule.steps:
            raise ArithmeticError("Incomplete head checks")
        torch.testing.assert_close(
            truth[2], old["log_true"].cuda(), rtol=0.0, atol=0.005
        )
    else:
        use = select_probes(prefix[: primary * 8], paths, primary)
    if schedule and not continuing:
        use.extend(
            primary * 8 + i
            for i in select_probes(prefix[primary * 8 :], paths, primary)
        )
        if len(set(map(tuple, prefix[use].tolist()))) != probes:
            raise ValueError("Duplicate probe prefix")
        if schedule.checked != schedule.steps:
            raise ArithmeticError("Incomplete head checks")
    truth = torch.stack(truth)[:, use]
    factors = (
        FixedHead(table)
        if c.frozen_head
        else SGDHead(table, keys, values, table.new_full((steps,), c.lr))
    )
    actual = F.linear(probe_h[use], head)
    rebuilt = factors(probe_h[use], torch.full((probes, c.draws), steps, device="cuda"))
    gap = (rebuilt - actual).abs().max().item()
    print("Terminal head maximum logit discrepancy", gap, flush=True)
    if gap > 0.002 or not torch.isfinite(rebuilt).all():
        raise ArithmeticError("Head reconstruction mismatch")
    native.save(
        out / "history.pt",
        dict(
            text=text.cpu(),
            features=features.cpu(),
            projection=proj.cpu(),
            losses=losses,
            head_max_error=gap,
            frozen_head=c.frozen_head,
            equality_checks=(schedule.checked + schedule.offset if schedule else steps)
            + 1
            if c.frozen_head
            else 0,
            steps=steps,
            checkpoint_steps=torch.arange(steps + 1)
            * (schedule.stride if schedule else 1)
            + (schedule.offset if schedule else 0),
            gain=c.gain,
            initial_query_only=query_activations,
            query_activations=query_activations,
            visible_paths=paths[-1]
            .masked_fill(F.pad(hidden_draws(spans[-1]), (1, 0), value=False), c.start)
            .cpu(),
            visible_masks=spans[-1].cpu(),
        ),
    )
    if c.random_init:
        native.save(
            out / "qwen_final.pt",
            dict(
                step=schedule.total if schedule else steps,
                model=lm.state_dict(),
                seed=SEED,
                frame=json.loads((native.SOURCE / "frame.json").read_text()),
                subject=asdict(c),
            ),
        )
    reconstructed = (
        head if c.frozen_head else torch.addmm(table, factors.values.T, factors.keys)
    )
    test = (
        prefix[use],
        ends[use],
        truth,
        probe_h[use],
        reconstructed,
        initial if query_activations else None,
        proj if query_activations else None,
    )
    factors.stride = schedule.stride if schedule else 1
    factors.offset = schedule.offset if schedule else 0
    return (
        (paths, spans, taps, anchor, base, states, text, features, factors),
        test,
        gap,
    )


def model_inputs(data, i):
    paths, spans, taps, _, _, _, text, features, _ = data
    return (
        torch.arange(len(text), device=text.device) * getattr(data[-1], "stride", 1)
        + getattr(data[-1], "offset", 0),
        paths[i],
        hidden_draws(spans[i]),
        text,
        features,
        spans[i],
        taps[i] if taps is not None else None,
    )


def objective_inputs(data, i, inputs):
    """Only training labels can use the original unredacted trajectory."""
    _, _, _, anchor, base, states, _, _, head = data
    hidden = inputs[2]
    rows, cols = torch.where(hidden)
    t = inputs[0][rows]
    if anchor is None:
        # The only target-dependent values used in the loss are teacher log probabilities.
        initial_lp = F.linear(base[i, rows, cols], head.initial).log_softmax(-1)
        change = head(states[i, rows, cols], t).log_softmax(-1) - initial_lp
        weights = 1.0 / (len(hidden) * hidden.sum(-1)[rows].float())
        return rows, cols, t, None, (initial_lp, change), weights
    start = anchor[i, rows, cols]
    teacher = head(states[i, rows, cols], t).log_softmax(-1)
    teacher -= F.linear(base[i, rows, cols], head.initial).log_softmax(-1)
    start_logp = F.linear(start, head.initial).log_softmax(-1)
    weights = 1.0 / (len(hidden) * hidden.sum(-1)[rows].float())
    return (rows, cols, t, start, teacher + start_logp, weights)


def objective(delta, head, prepared):
    rows, cols, t, start, label, weights = prepared
    if start is None:
        initial, shift = delta[rows, cols].chunk(2, -1)
        predicted_initial = F.linear(initial, head.initial).log_softmax(-1)
        predicted_change = head(initial + shift, t).log_softmax(-1) - predicted_initial
        init_loss = (predicted_initial - label[0]).square().mean(-1)
        change_loss = (predicted_change - label[1]).square().mean(-1)
        return ((init_loss + change_loss) * weights).sum()
    logp = head(start + delta[rows, cols], t).log_softmax(-1)
    return ((logp - label).square().mean(-1) * weights).sum()


@torch.no_grad()
def predict_states(net, control, inputs, prefix, *, initial=None, proj=None):
    """Predict each forward conditional from visible tokens and history alone by default."""
    steps, paths, _, text, features, spans, taps = inputs
    use = net.config.query_activations
    if not use and (initial is not None or proj is not None or taps is not None):
        raise ValueError("This estimator forbids query activations and a query tower")
    h = paths.size(0)
    # Each event is scored in five separate passes, using only its forward prefix.
    # The other rows stay fixed across probes and arms.
    probe_paths = F.pad(prefix, (0, 1), value=net.subject.start)
    predictions = []
    positions = torch.arange(prefix.size(1), device=prefix.device)
    for i in range(prefix.size(1)):
        mask = torch.stack([positions > i, positions >= i]).expand(len(prefix), -1, -1)
        if use:
            anchor, q = reference(initial, probe_paths, mask, proj)
        values = []
        for j in range(len(prefix)):
            x = paths.clone()
            x[-1].fill_(net.subject.start)
            x[-1, : i + 1] = probe_paths[j, : i + 1]
            m = spans.clone()
            m[-1] = mask[j]
            z = None
            if use:
                z = taps.clone()
                z[-1] = q[j]
            result = net(
                steps, x, hidden_draws(m), text, features, m, z, control=control
            )
            values.append(result[h - 1, i])
        output = torch.stack(values)
        if use:
            predictions.append(anchor[:, i] + output)
        else:
            predicted_initial, shift = output.chunk(2, -1)
            predictions.append(predicted_initial + shift)
    return torch.stack(predictions, dim=1)


@torch.no_grad()
def evaluate(net, control, data, test, cutoff):
    prefix, ends, truth, true_h, readout, initial, proj = test
    predicted_h = predict_states(
        net, control, model_inputs(data, -1), prefix, initial=initial, proj=proj
    )
    lp = F.linear(predicted_h, readout).double().log_softmax(-1)
    predicted = joint(lp, prefix, ends)
    final = truth[-1]
    peak = truth.amax(0)
    report = metrics(final, peak, predicted, cutoff)
    tokens = torch.cat(
        [prefix[:, None, 1:].expand(-1, ends.size(1), -1), ends[:, :, None]], -1
    )
    radii = (predicted_h.double() - true_h.double()).norm(dim=-1)
    bounds = contrast_bound(lp, readout, tokens, radii)
    slack = bounds - (predicted - final).abs()
    report["measured_radius_bound"] = dict(
        median_log_bound=bounds.median().item(),
        max_log_bound=bounds.max().item(),
        min_slack=slack.min().item(),
        violations=int((slack < -1e-3).sum()),
        max_radius=radii.max().item(),
    )
    report["initial_top128"] = metrics(
        final[:, :128], peak[:, :128], predicted[:, :128], cutoff
    )["all"]
    report["uniform_tail"] = metrics(
        final[:, 128:], peak[:, 128:], predicted[:, 128:], cutoff
    )["all"]
    return report, dict(
        prefixes=prefix.cpu(),
        endings=ends.cpu(),
        log_true=final.cpu(),
        log_initial=truth[0].cpu(),
        log_pred=predicted.cpu(),
        log_peak=peak.cpu(),
        log_bound=bounds.cpu(),
        radii=radii.cpu(),
    )


def run(
    out,
    steps,
    updates,
    publish,
    *,
    frozen_head=True,
    random_init=True,
    schedule=None,
    query_activations=False,
):
    if not (1 <= steps <= 128 and 1 <= updates <= 512):
        raise ValueError("Outside single GPU budget")
    torch.manual_seed(SEED)
    start = time.monotonic()
    if schedule and (not random_init or not frozen_head or schedule.row_count != steps):
        raise ValueError("Long run needs the random subject and frozen frame")
    c = Tower(
        frozen_head=frozen_head,
        random_init=random_init,
        gain=schedule.gain if schedule else 1.0,
        lr=schedule.peak_lr if schedule else 0.005,
    )
    cfg = Config(
        width=192,
        depth=4,
        heads=6,
        linear_heads=2,
        directional=True,
        query_activations=query_activations,
    )
    probes = 32 if schedule else 16
    cutoff = 1e-18
    args = dict(
        steps=steps,
        rows=steps + 1,
        updates=updates,
        width=cfg.width,
        depth=cfg.depth,
        arms=["history", "step"],
        objectives=["cumulative"],
        rare_cutoff=cutoff,
        probes=probes,
        directional=True,
        qwen=True,
        random_init=random_init,
        frozen_head=c.frozen_head,
        seed=SEED,
        lr=0.0003,
        initial_query_only=query_activations,
        query_activations=query_activations,
        initial_distribution="teacher_skip" if query_activations else "learned",
    )
    if schedule:
        args.update(schedule.params())
    out.mkdir(parents=True, exist_ok=False)
    native.write(
        out / "config.json",
        dict(
            args=args,
            subject=asdict(c),
            config=asdict(cfg),
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        ),
    )

    def progress(stage, index, total, **extra):
        stats = dict(
            stage=stage,
            index=index,
            total=total,
            elapsed=time.monotonic() - start,
            gpu_gb=torch.cuda.max_memory_allocated() / 1e9,
            **extra,
        )
        print(stats, flush=True)
        native.write(out / "progress.json", stats)
        publish()

    (out / "loss.jsonl").touch()
    progress(
        "Loading Qwen",
        schedule.offset if schedule else 0,
        schedule.total if schedule else steps,
    )
    data, test, gap = bank(
        c, steps, updates, probes, out, progress, schedule, query_activations
    )
    head = data[-1]
    models = {}
    for arm in args["arms"]:
        torch.manual_seed(SEED + 2)
        net = Estimator(
            c,
            cfg,
            token=Tokens(
                head.initial / c.gain if schedule else head.initial, cfg.width
            ),
            output_size=head.initial.size(1) * (1 if query_activations else 2),
        ).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=args["lr"], betas=(0.9, 0.98))
        models["cumulative_" + arm] = (net, opt, arm == "step")
    nparams = sum(p.numel() for p in net.parameters())
    print("Parameters per estimator", nparams, flush=True)
    with (out / "loss.jsonl").open("a") as log:
        for i in range(updates):
            args_net = model_inputs(data, i)
            prepared = objective_inputs(data, i, args_net)
            row = dict(update=i + 1, steps=args_net[0].tolist())
            for name, (net, opt, control) in models.items():
                opt.zero_grad(set_to_none=True)
                pred = net(*args_net, control=control)
                value = objective(pred, head, prepared)
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                row[name] = value.item()
            if i + 1 == min(16, updates):
                early = models["cumulative_history"][0]
                native.save(
                    out / "early.pt",
                    dict(
                        state=early.state_dict(),
                        config=asdict(cfg),
                        subject=asdict(c),
                        control=False,
                        objective="cumulative",
                        update=i + 1,
                    ),
                )
            del prepared
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if (i + 1) % 16 == 0 or i in (0, updates - 1):
                log.flush()
                progress(
                    "Training",
                    i + 1,
                    updates,
                    params=nparams,
                    loss=row["cumulative_history"],
                )
    for name, (net, opt, ctrl) in models.items():
        native.save(
            out / (name + ".pt"),
            dict(
                state=net.state_dict(),
                update=updates,
                config=asdict(cfg),
                subject=asdict(c),
                control=ctrl,
                objective="cumulative",
            ),
        )
    prefix, ends, truth, _, readout, initial, proj = test
    with torch.no_grad():
        frozen = truth[0]
        if query_activations:
            h0 = initial(input_ids=prefix, use_cache=False).last_hidden_state
            frozen = joint(F.linear(h0, readout).double().log_softmax(-1), prefix, ends)
        peak = truth.amax(0)
        baseline = dict(
            pretrained=metrics(truth[-1], peak, truth[0], cutoff),
            frozen_body=metrics(truth[-1], peak, frozen, cutoff),
            max_head_logit_error=gap,
            frozen_head=c.frozen_head,
            equality_checks=(schedule.checked + schedule.offset if schedule else steps)
            + 1
            if c.frozen_head
            else 0,
            parameters=nparams,
        )
        native.write(out / "baseline.json", baseline)
    results = {}
    val = model_inputs(data, -1)
    prepared = objective_inputs(data, -1, val)
    for j, (name, (net, _, ctrl)) in enumerate(models.items()):
        progress("Evaluating", j, len(models))
        net.eval()
        report, events = evaluate(net, ctrl, data, test, cutoff)
        with torch.no_grad():
            report["heldout_objective"] = objective(
                net(*val, control=ctrl), head, prepared
            ).item()
        if schedule:
            report["top_or_frequent_128"] = report.pop("initial_top128")
            for key, sl in (
                ("legacy_probes", slice(0, 16)),
                ("pile_probes", slice(16, None)),
            ):
                report[key] = metrics(
                    events["log_true"][sl],
                    events["log_peak"][sl],
                    events["log_pred"][sl],
                    cutoff,
                )["all"]
        native.save(out / (name + ".events.pt"), events)
        results[name] = report
        print(name, report["all"], report["measured_radius_bound"], flush=True)
    native.write(out / "metrics.json", results)
    progress("Complete", updates, updates, params=nparams, head_logit_error=gap)
    return {k: v["all"] for k, v in results.items()}


def load_frame(directory):
    directory = Path(directory)
    path = directory / "head.pt"
    info = json.loads((directory / "frame.json").read_text())
    if (
        native.sha(path) != info["sha256"]
        or info["max_abs_column_sum"] > 1e-5
        or info["gram_frobenius"] > 1e-5
    ):
        raise ValueError("Unexpected centered orthonormal frame")
    table = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if table.shape != (native.V, 1024) or table.requires_grad:
        raise ValueError("Incorrect fixed vocabulary matrix")
    return table


def restore(path, directory=None, *, device="cpu"):
    """Load the estimator with the same immutable vocabulary frame used for its run."""
    from safetensors import safe_open

    d = torch.load(path, weights_only=True, map_location="cpu")
    config, subject = (
        Config(
            **(
                {"query_activations": "tap_read.query.weight" in d["state"]}
                | d["config"]
            )
        ),
        Tower(**({"frozen_head": False} | d["subject"])),
    )
    if subject.random_init:
        table = load_frame(
            directory or Path(path).parent.parent / "checkpoint_grid_qwen_frame_1216"
        )
    else:
        directory = directory or native.SOURCE
        shard = Path(directory) / native.SHARD
        digest = json.loads(native.INPUTS.read_text())["qwen/" + native.SHARD]
        if native.sha(shard) != digest:
            raise ValueError("Unexpected Qwen checkpoint")
        with safe_open(str(shard), framework="pt", device="cpu") as weights:
            table = weights.get_tensor(
                "model.language_model.embed_tokens.weight"
            ).float()
    net = Estimator(
        subject,
        config,
        token=Tokens(table, config.width),
        output_size=d["state"]["readout.1.weight"].size(0),
    )
    net.load_state_dict(d["state"], strict=True)
    return net.to(device).eval(), d["control"], d["update"]


@torch.no_grad()
def restore_head(table, history, c, step=None):
    """Replay untied vocabulary SGD from the saved pre-update normalized states."""
    text = history["text"].to(table.device)
    f = history["features"].to(table.device)
    step = history["steps"] if step is None else step
    if not (0 <= step < len(text)) or not native.safe(text).all():
        raise ValueError("Invalid history or checkpoint")
    if history.get("frozen_head", False):
        return table.detach() * history.get("gain", 1.0)
    head = table.clone()
    off = 2 * (c.layers + 1) * c.width
    for t in range(1, step + 1):
        h = f[t, :, off : off + table.size(1)]
        r = residual(F.linear(h, head), text[t, 1:])
        head.addmm_(r.T, h, alpha=c.lr / c.block)
    return head
