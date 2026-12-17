"""Paired four-choice math evaluation after all adapter states are fixed."""

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import torch

from . import compute
from .baselines import per_problem


BOOTSTRAPS = 10000
EOS, CHAT_END, THINK_END = 248044, 248046, 248069


def _groups(test, n):
    # Presentation order is shuffled inside each 32-question block. Merge
    # collisions of identical option sets instead of guessing the quartet.
    groups = []
    for i in range(n):
        if "choices" in test:
            key = (i // 32, int(test["level"][i]), tuple(test["choices"][i]))
        else:
            key = (i // 32,)
        groups.append(key)
    ids = {key: i for i, key in enumerate(dict.fromkeys(groups))}
    return torch.tensor([ids[key] for key in groups])


def _intervals(diff, strata, group, seed):
    """Resample paired rows or whole clusters within level, holding level weights fixed.

    Columns are contrasts. Using the same multiplicities for every column is
    faster than repeating the bootstrap separately for every arm and metric.
    """
    rng = torch.Generator().manual_seed(seed)
    means = diff.new_zeros(BOOTSTRAPS, diff.size(1))
    units = 0
    for s in strata.unique():
        mask = strata == s
        keys, inv, counts = torch.unique(
            group[mask], return_inverse=True, return_counts=True
        )
        m = len(keys)
        units += m
        sums = diff.new_zeros(m, diff.size(1)).index_add_(0, inv, diff[mask])
        for chunk in means.split(512):
            draws = torch.randint(m, (len(chunk), m), generator=rng)
            weights = diff.new_zeros(len(chunk), m)
            weights.scatter_add_(1, draws, torch.ones_like(weights))
            estimate = (weights @ sums) / (weights @ counts.double())[:, None]
            chunk.add_(estimate, alpha=len(inv) / len(diff))
    bounds = torch.quantile(means, means.new_tensor([0.025, 0.975]), dim=0)
    return [dict(n=units, low=lo, high=hi) for lo, hi in bounds.T.tolist()]


def _mc_se(paired_attempts):
    """Standard error of the fixed-panel mean due only to independent draws."""
    n, k = paired_attempts.shape
    if k < 2:
        return None
    return (paired_attempts.double().var(1).sum() / k).sqrt().item() / n


def _view(data, ids, levels, clusters, seed, exact_groups):
    methods, pairs = {}, defaultdict(dict)
    for name, (scores, attempts) in data.items():
        methods[name] = {key: float(val[ids].mean()) for key, val in scores.items()}
        methods[name]["mc_se"] = _mc_se(attempts["expected"][ids])
    # Ensure the direction is independent of the order in which models ran.
    order = [m for m in ("start", "rl", "fixed", "recursive") if m in data]
    columns, diffs = [], []
    for right, left in combinations(order, 2):
        a, b = data[left][0], data[right][0]
        for metric in a:
            columns.append((left, right, metric))
            diffs.append(a[metric][ids] - b[metric][ids])
    if diffs:
        d = torch.stack(diffs, dim=1)
        problem = _intervals(d, levels[ids], ids, seed)
        # Without options, resample complete 32-question blocks. Each block
        # already has the same proportions of level 4 and 5 problems.
        strata = levels[ids] if exact_groups else torch.zeros_like(ids)
        grouped = _intervals(d, strata, clusters[ids], seed + 1)
        for i, (left, right, key) in enumerate(columns):
            row = dict(delta=d[:, i].mean().item(), **problem[i], cluster=grouped[i])
            if key in data[left][1]:
                a, b = data[left][1][key], data[right][1][key]
                row["mc_se"] = _mc_se(a[ids] - b[ids])
            pairs[f"{left}-{right}"][key] = row
    return dict(n=len(ids), methods=methods, paired=dict(pairs))


@torch.no_grad()
def _generate(model, x, steps, cue, choices, repeats, batch, seed, name, progress):
    # No answer key, group identity, topic or difficulty reaches generation.
    rng = torch.Generator(device=model.table.device).manual_seed(seed)
    actions, probabilities, diagnostics = [], [], []
    chunks = x.split(batch)
    for i, part in enumerate(chunks, 1):
        paths = model.generate(
            part.to(model.table.device), steps, rng, cue, choices, repeats=repeats
        )
        a = paths.actions.reshape(len(part), repeats)
        p = paths.answer_logits.float().softmax(-1).reshape(len(part), repeats, 4)
        tokens = paths.reasoning
        eos = (tokens == EOS).any(1)
        chat = (tokens == CHAT_END).any(1)
        flags = torch.stack((eos, chat, eos | chat, (tokens == THINK_END).any(1)), 1)
        actions.append(a.cpu())
        probabilities.append(p.cpu())
        diagnostics.append(flags.reshape(len(part), repeats, 4).float().mean(1).cpu())
        del paths
        if i % 8 == 0 or i == len(chunks):
            progress(
                dict(
                    stage="eval",
                    method=name,
                    step=i,
                    batches=len(chunks),
                    questions=min(i * batch, len(x)),
                )
            )
    return torch.cat(actions), torch.cat(probabilities), torch.cat(diagnostics)


@torch.no_grad()
def evaluate(
    model,
    test,
    states,
    steps,
    cue,
    choices,
    progress,
    out,
    n=256,
    repeats=4,
    batch=24,
    seed=8200,
):
    """Estimate one-attempt accuracy using paired, actually generated scratchpads.

    The primary metric integrates the final answer conditional on each generated
    history. Oracle pass and plurality metrics use sampled choices instead.
    """
    if not 0 < n <= len(test["x"]) or n % 32 or repeats < 1 or batch < 1:
        raise ValueError(
            "Use complete 32-question blocks and positive repeats and batch size"
        )
    if len(choices) != 4 or not states or len(set(test["id"][:n])) != n:
        raise ValueError("Expected unique questions, four choices and saved states")
    path = Path(out) / "questions.json"
    if path.exists():
        raise FileExistsError(path)
    x = test["x"][:n]
    clusters = _groups(test, n)
    original = {k: v.detach().clone() for k, v in model.adapter.state_dict().items()}
    generated = {}
    try:
        for name, state in states.items():
            model.adapter.load_state_dict(state)
            generated[name] = _generate(
                model, x, steps, cue, choices, repeats, batch, seed, name, progress
            )
    finally:
        model.adapter.load_state_dict(original)

    y, levels = test["y"][:n].cpu(), test["level"][:n].cpu()
    for cluster in clusters.unique():
        counts = y[clusters == cluster].bincount(minlength=4)
        if not (counts == counts[0]).all():
            raise ValueError("Unbalanced option groups")
    questions = [
        dict(
            id=test["id"][i],
            topic=test["topic"][i],
            level=int(levels[i]),
            gold=int(y[i]),
            cluster=int(clusters[i]),
            choices=test["choices"][i] if "choices" in test else None,
            methods={},
        )
        for i in range(n)
    ]
    data, diagnostics = {}, {}
    flags = ("end_of_text", "chat_end", "early_eos", "closed_think_before_cue")
    ids = torch.arange(n)
    for name, (actions, probs, quality) in generated.items():
        scores = per_problem(actions, y, probs)
        hit = (actions == y[:, None]).double()
        attempts = {
            "single": hit,
            "pass@1": hit,
            "majority@1": hit,
            "expected": probs[ids, :, y].double(),
        }
        data[name] = scores, attempts
        diagnostics[name] = dict(
            **dict(zip(flags, quality.mean(0).tolist())),
            answer_counts=actions.flatten().bincount(minlength=4).tolist(),
            mean_answer_probs=probs.mean((0, 1)).tolist(),
            conditional_entropy_nats=float(
                -torch.special.xlogy(probs, probs).sum(-1).mean()
            ),
        )
        for i, q in enumerate(questions):
            q["methods"][name] = dict(
                actions=actions[i].tolist(),
                probs=probs[i].tolist(),
                **{k: float(v[i]) for k, v in scores.items()},
                **dict(zip(flags, quality[i].tolist())),
            )
    exact_groups = "choices" in test
    result = _view(data, ids, levels, clusters, seed, exact_groups)
    result["levels"] = {
        str(level): _view(
            data, ids[levels == level], levels, clusters, seed, exact_groups
        )
        for level in levels.unique().tolist()
    }
    costs = {}
    for k in (int(m[5:]) for m in scores if m.startswith("pass@")):
        costs[str(k)] = compute.generate(
            1,
            x.size(1),
            steps,
            len(cue),
            k,
            model.adapter.down.out_features,
            len(choices),
            fallback=True,
        )
    result.update(
        seed=seed,
        repeats=repeats,
        batch=batch,
        prefix=x.size(1),
        steps=steps,
        choices=torch.as_tensor(choices).tolist(),
        primary="expected",
        diagnostics=diagnostics,
        inference_flops=costs,
        evaluation_flops=n * len(states) * costs[str(repeats)],
        prompt_checks=dict(
            unique_ids=n,
            unique_prefixes=len(x.unique(dim=0)),
            gold_counts=y.bincount(minlength=4).tolist(),
            clusters=len(clusters.unique()),
            cluster_by="block, level and ordered options"
            if exact_groups
            else "block of 32",
        ),
        uncertainty=dict(
            draws=BOOTSTRAPS,
            interval="95% paired percentile bootstrap over questions within level. "
            "Cluster intervals preserve shared options and balanced labels.",
            mc_se="Fixed-question sampling error from paired repeated attempts. "
            "Do not add to the bootstrap interval. Neither captures training-seed variation.",
        ),
    )
    with path.open("x") as f:
        json.dump(questions, f, allow_nan=False)
        f.write("\n")
    return result
