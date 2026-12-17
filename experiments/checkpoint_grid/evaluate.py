"""Estimate complete five-byte events by forward reveals on unseen prefixes."""

import math

import torch

from experiments.checkpoint_joint.data import generator
from experiments.checkpoint_joint.model import random_mask
from experiments.rare_arc.subject import safe_paths
from .model import loss
from .subject import stratified
from .directional import draw_spans, hidden_draws, query_traces


def held_out(subject, seen, count, seed):
    """Alternate LM and uniform proposals. No training query prefix reuse."""
    rng, c = generator(seed), subject.config
    prefixes = {}
    for _ in range(100):
        if len(prefixes) == count:
            break
        lm = subject.roll(subject.last, rng, count)[:, :-1]
        uniform = torch.randint(c.vocab, lm.shape, generator=rng)
        uniform[:, 0] = c.start
        for a, b in zip(lm.tolist(), uniform.tolist()):
            for candidate in [a, b]:
                if len(prefixes) < count and tuple(candidate) not in seen:
                    prefixes[tuple(candidate)] = None
    if len(prefixes) != count:
        raise ValueError("Too few distinct unseen evaluation prefixes")
    result = torch.tensor(list(prefixes))
    if not safe_paths(result).all():
        raise ValueError("Excluded evaluation prefix")
    return result


def log_events(logp, prefixes):
    """For each prefix [start,...] use all vocabulary endings."""
    earlier = logp[:, :-1].gather(2, prefixes[:, 1:, None]).sum(1)
    return earlier + logp[:, -1]


def sweep(subject, rows, seed):
    """Every incoming update exactly once, with matched random distractor queries."""
    # Sample one random step from each of the strata, replacing just the
    # target stratum to guarantee inclusion. Other rows remain independent.
    rng = generator(seed)
    for t in range(1, subject.last + 1):
        ids = stratified(subject.last, rows, rng)
        if t == subject.last:
            row = rows - 1
        else:
            row = (t * (rows - 2) - 1) // (subject.last - 1) + 1
            ids[row] = t
        yield t, row, ids


@torch.no_grad()
def score_queries(model, control, subject, prefixes, ids, row, seed, device, batch):
    """Predict every forward conditional without disclosing any future query token."""
    c = subject.config
    rng = generator(seed)
    paths = torch.cat([subject.roll(i, rng) for i in ids.tolist()])
    directional = getattr(getattr(model, "config", None), "directional", False)
    if directional:
        spans = draw_spans(len(ids), c.draws, rng)
        masks = hidden_draws(spans)
    else:
        masks = random_mask(len(ids), c.draws, rng)
    records = subject.records
    # Identical prefixes use the same prediction. All queries have the same
    # distractors, and each answer is hidden in both tagged views.
    requests = list(
        dict.fromkeys(
            tuple(p[: j + 1]) for p in prefixes.tolist() for j in range(c.draws)
        )
    )
    scores = {}
    initial_only = getattr(model, "initial_only", False)
    use_queries = getattr(
        getattr(model, "config", None), "query_activations", False
    ) and (not control or initial_only)
    if directional:
        # Reveal matching contiguous prefixes in both streams. Compute the
        # distractors only once, even when scoring many prefixes in batches.
        prompts = torch.full((len(requests), c.draws + 1), c.start, dtype=torch.long)
        for i, p in enumerate(requests):
            prompts[i, : len(p)] = torch.tensor(p)
        sizes = torch.tensor(list(map(len, requests)))[:, None]
        indices = torch.arange(c.draws)
        prompt_masks = torch.stack([indices >= sizes, indices >= sizes - 1], 1)
        if use_queries:
            bank = query_traces(
                subject,
                torch.cat([paths, prompts]),
                torch.cat([spans, prompt_masks]),
                initial_only=initial_only,
            )
    for start in range(0, len(requests), batch):
        chunk = requests[start : start + batch]
        n = len(chunk)
        xs = paths.expand(n, -1, -1).clone()
        flags = masks.expand(n, -1, -1).clone()
        for k, p in enumerate(chunk):
            xs[k, row, : len(p)] = torch.tensor(p)
            flags[k, row] = torch.arange(c.draws) >= len(p) - 1
        inputs = [
            ids.expand(n, -1),
            xs,
            flags,
            records.text[ids].expand(n, -1, -1),
            records.features[ids].expand(n, -1, -1, -1),
        ]
        if directional:
            view_masks = spans.expand(n, -1, -1, -1).clone()
            view_masks[:, row] = prompt_masks[start : start + n]
            inputs.append(view_masks)
            if use_queries:
                taps = bank[: len(ids)].unsqueeze(0).expand(n, -1, -1, -1, -1).clone()
                taps[:, row] = bank[len(ids) + start : len(ids) + start + n]
                inputs.append(taps)
        result = (
            model(*(x.to(device) for x in inputs), control=control)[:, row]
            .cpu()
            .double()
        )
        for k, p in enumerate(chunk):
            scores[p] = result[k, len(p) - 1]
    return torch.stack(
        [
            torch.stack([scores[tuple(p[: j + 1])] for j in range(c.draws)])
            for p in prefixes.tolist()
        ]
    )


def summary(true, pred):
    err = (pred - true).abs()
    return dict(
        n=true.numel(),
        mean_abs_log_error=err.mean().item(),
        median_factor=err.median().exp().item(),
        within_two=(err <= math.log(2)).double().mean().item(),
    )


def metrics(true, peak, pred, cutoff):
    result = {"all": summary(true, pred)}
    rare = true < math.log(cutoff)
    for name, group in (
        ("always_rare", peak < math.log(cutoff)),
        ("became_rare", rare & (peak >= math.log(cutoff))),
    ):
        result[name] = summary(true[group], pred[group]) if group.any() else {"n": 0}
    result["by_true_decade"] = {}
    result["calibration_by_predicted_decade"] = {}
    for scores, name in (
        (true, "by_true_decade"),
        (pred, "calibration_by_predicted_decade"),
    ):
        bins = (scores / math.log(10)).floor().long()
        for k in bins.unique().tolist():
            mask = bins == k
            result[name][str(k)] = {
                **summary(true[mask], pred[mask]),
                "mean_true": true[mask].exp().mean().item(),
                "mean_predicted": pred[mask].exp().mean().item(),
            }
    return result


@torch.no_grad()
def evaluate(
    model, objective, control, subject, prefixes, rows, seed, device, batch, cutoff
):
    model.eval()
    directional = getattr(getattr(model, "config", None), "directional", False)
    validation = subject.sample(rows, seed, directional=directional)
    initial_only = getattr(model, "initial_only", False)
    use_queries = getattr(
        getattr(model, "config", None), "query_activations", False
    ) and (not control or initial_only)
    z = model(
        *validation.inputs(
            device,
            subject if use_queries else None,
            initial_only=initial_only,
        ),
        control=control,
    )
    held_loss = loss(z, validation, objective).item()
    truth = torch.stack(
        [
            log_events(subject.load(t)(prefixes)[0].double().log_softmax(-1), prefixes)
            for t in range(subject.last + 1)
        ]
    )
    accumulated = torch.zeros(
        len(prefixes), subject.config.draws, subject.config.vocab, dtype=torch.double
    )
    for t, row, ids in sweep(subject, rows, seed + 1):
        if objective == "local" or t == subject.last:
            accumulated += score_queries(
                model, control, subject, prefixes, ids, row, seed + 2 + t, device, batch
            )
    # CE predicts logits, cumulative predicts displacement from uniform, local
    # telescopes every adjacent log change. All three normalize at the endpoint.
    predicted = log_events(accumulated.log_softmax(-1), prefixes)
    peak = truth.amax(0)
    report = metrics(truth[-1], peak, predicted, cutoff)
    report["heldout_objective"] = held_loss
    return report, dict(
        prefixes=prefixes, log_true=truth[-1], log_peak=peak, log_pred=predicted
    )
