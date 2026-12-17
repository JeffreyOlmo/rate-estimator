"""On-policy RLOO, sampling controls and paired uncertainty for four-choice math."""

import torch
from torch.nn import functional as F

from . import compute


def rl_step(subject, opt, x, y, steps, rng, cue, choices, k=4):
    """Maximize single-attempt success with an independent leave-one-out baseline.

    The score is the sum over all reasoning tokens and the sampled answer.
    Generation is detached. Replaying the adapter on those cached states is
    exact for this frozen tower. Only the adapter receives an optimizer step.
    """
    if k < 2 or len(choices) != 4 or not len(x) or y.shape != (len(x),):
        raise ValueError(
            "Expected aligned prompts, four choices and at least two draws"
        )
    if y.dtype != torch.long or not ((y >= 0) & (y < 4)).all():
        raise ValueError("Expected answer indices in 0..3")
    params = tuple(subject.adapter.parameters())
    if {id(p) for g in opt.param_groups for p in g["params"]} != {
        id(p) for p in params
    }:
        raise ValueError("Use an optimizer for the subject adapter alone")
    opt.zero_grad(set_to_none=True)
    batch = subject.generate(x, steps, rng, cue, choices, repeats=k)
    reward = (batch.actions.reshape(len(x), k) == y.to(x.device)[:, None]).float()
    totals = reward.sum(1, keepdim=True)
    advantage = reward - (totals - reward) / (k - 1)
    informative = int(((totals > 0) & (totals < k)).sum())
    rank = subject.adapter.down.out_features
    generation = compute.generate(
        len(x), x.size(1), steps, len(batch.cue), k, rank, len(choices), fallback=True
    )
    replay = 0
    loss_value = grad_norm = 0.0
    if informative:
        # Keep constant groups in the denominator for an unbiased raw gradient.
        log_joint = subject.replay(batch, chunk=128).sum(-1).reshape_as(advantage)
        loss = -(advantage * log_joint).mean()
        loss.backward(inputs=params)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        loss_value, grad_norm = loss.item(), norm.item()
        replay = compute.replay(len(x) * k, steps, rank, len(choices), chunk=128)
    # All-constant groups carry no information. Avoid Adam momentum drift.
    return dict(
        flops=generation + replay,
        generation_flops=generation,
        replay_flops=replay,
        draws=reward.numel(),
        hits=int(totals.sum()),
        informative=informative,
        skipped=not informative,
        loss=loss_value,
        grad_norm=grad_norm,
    )


@torch.no_grad()
def per_problem(samples, y, probs=None):
    """Per-question scores. A trial of size k uses k consecutive attempts.

    Average complete disjoint trials at each k, ignoring an incomplete final
    block. pass@k credits any correct sample and needs an oracle. majority@k
    selects the plurality with uniform tie breaking, integrated exactly.
    """
    if samples.ndim != 2 or not samples.numel() or y.shape != (len(samples),):
        raise ValueError("Expected actions [problems, attempts] and labels [problems]")
    samples, y = samples.cpu(), y.cpu()
    for t in (samples, y):
        if t.dtype != torch.long or not ((t >= 0) & (t < 4)).all():
            raise ValueError("Expected zero-based answer indices in 0..3")
    n, total = samples.shape
    hit = samples == y[:, None]
    result = dict(single=hit.double().mean(1))
    if probs is not None:
        if probs.shape != (n, total, 4) or not probs.is_floating_point():
            raise ValueError("Expected four conditional probabilities per attempt")
        tol = max(1e-5, torch.finfo(probs.dtype).eps)
        p = probs.cpu().double()
        if not ((p >= 0) & (p <= 1)).all() or (p.sum(-1) - 1).abs().max() > tol:
            raise ValueError("Expected normalized probabilities")
        # Average over sampled reasoning while integrating the last choice.
        result["expected"] = p[torch.arange(n), :, y].mean(1)
    k = 1
    while True:
        end = total // k * k
        votes = F.one_hot(samples[:, :end], 4).reshape(n, -1, k, 4).sum(2)
        winners = votes == votes.amax(2, keepdim=True)
        selected = winners[torch.arange(n), :, y].double() / winners.sum(-1)
        result[f"pass@{k}"] = hit[:, :end].reshape(n, -1, k).any(2).double().mean(1)
        result[f"majority@{k}"] = selected.mean(1)
        if k == total:
            return result
        k = min(2 * k, total)


def summarize(samples, y, probs=None):
    """Equal weight per problem. Return JSON-ready rates, all on a 0–1 scale."""
    scores = per_problem(samples, y, probs)
    return dict(
        n=len(samples),
        k=samples.size(1),
        **{m: v.mean().item() for m, v in scores.items()},
    )


def paired(left, right, seed=12345, draws=10000):
    """95% percentile bootstrap for left minus right on aligned problems.

    Each input holds one score per problem. Repetition within a problem is
    already averaged. These intervals do not capture training-seed variation.
    """
    a, b = [
        torch.as_tensor(v, device="cpu", dtype=torch.float64) for v in (left, right)
    ]
    if a.ndim != 1 or a.shape != b.shape or not a.numel() or draws < 2:
        raise ValueError("Expected aligned nonempty vectors and at least two draws")
    diff = a - b
    if not diff.isfinite().all():
        raise ValueError("Nonfinite paired scores")
    rng = torch.Generator().manual_seed(seed)
    boot = torch.empty(draws, dtype=torch.float64)
    for block in boot.split(512):
        idx = torch.randint(len(diff), (len(block), len(diff)), generator=rng)
        block.copy_(diff[idx].mean(1))
    low, high = torch.quantile(boot, boot.new_tensor([0.025, 0.975])).tolist()
    return dict(
        n=len(diff),
        delta=diff.mean().item(),
        low=low,
        high=high,
        seed=seed,
        draws=draws,
    )
