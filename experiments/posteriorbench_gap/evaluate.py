"""Isolated forward scores and an independent finite-law posterior/IS audit."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch

from .model import Estimator
from .train import load_bank
from .prepare import check_bank


@torch.inference_mode()
def inverse(model, x, tape, queries, batch=32):
    """log q_B(x | y) on a Cartesian panel. Reuse exact visible prefixes only.

    x contains candidate inputs, never their associated outcomes. For each prefix
    use a single representative's causal tape. No native activation after that
    prefix is visible. The output tail stays hidden for a short event.
    """
    n, m = model.cfg.inputs, model.cfg.outputs
    size, k = queries.shape
    if x.size(1) != n or k > m:
        raise ValueError("Wrong prefix dimensions")
    device = next(model.parameters()).device
    logq = torch.zeros((size, len(x)), dtype=torch.float64)
    for t in range(n):
        prefixes, ids = [], {}
        index = []
        for i, row in enumerate(x[:, :t].tolist()):
            key = tuple(row)
            if key not in ids:
                ids[key] = len(prefixes)
                prefixes.append(i)
            index.append(ids[key])
        num = len(prefixes)
        states = []
        for flat in torch.arange(num * size).split(batch):
            row = torch.tensor(prefixes)[flat % num]
            tokens = torch.zeros((len(row), n + m), dtype=torch.long)
            mask = torch.ones_like(tokens, dtype=torch.bool)
            tokens[:, :t] = x[row, :t]
            tokens[:, n : n + k] = queries[flat // num]
            mask[:, :t] = False
            mask[:, n : n + k] = False
            visible = tape[row].to(device) if t and model.cfg.read_native else None
            h = model(tokens.to(device), mask.to(device), visible)
            states.append(h[:, t].cpu())
        states = torch.cat(states).view(size, num, -1)
        for ii in torch.arange(size).split(batch):
            h = states[ii][:, index].to(device)
            target = x[:, t].expand(len(ii), -1).to(device)
            logq[ii] += model.head.logp(h, target).double().cpu()
    return logq


def relative_variance(prior, hit, proposal):
    """One draw of X from the proposal, then one Y given that X."""
    p = hit @ prior
    posterior = hit * prior / p[:, None]
    between = ((posterior - proposal).square() / proposal).sum(1)
    within = (hit * (1 - hit) * prior.square() / proposal).sum(1) / p.square()
    return between + within


def proposal_stats(prior, success, logq, mix, draws, gen):
    """Exact operating characteristics plus sampled, ordinary (not self-normalized) IS."""
    if not (0 < mix <= 1 and draws > 0):
        raise ValueError("Use a positive defensive mixture and draw count")
    hit = success.double()
    rate = hit @ prior
    if (rate <= 0).any():
        raise ValueError("Audit requires positive reference events")
    restricted = logq.softmax(1)
    proposal = (1 - mix) * restricted + mix * prior
    truth = hit * prior / rate[:, None]
    relative_var = relative_variance(prior, hit, proposal)
    log_positive = truth.masked_fill(truth == 0, 1).log()
    posterior_kl = (truth * (log_positive - logq)).sum(1)
    proposal_kl = (truth * (log_positive - proposal.log())).sum(1)
    # Exact weighted mean checks the proposal and correction independently of draws.
    terms = hit * prior / proposal
    torch.testing.assert_close((terms * proposal).sum(1), rate)
    sampled = torch.multinomial(proposal, draws, replacement=True, generator=gen)
    observed = hit.gather(1, sampled)
    if success.dtype != torch.bool:
        observed = torch.bernoulli(observed, generator=gen)
    weights = (prior / proposal).gather(1, sampled)
    return dict(
        hit_probability=(hit * proposal).sum(1),
        raw_hit_probability=(hit * logq.exp()).sum(1),
        posterior_kl=posterior_kl,
        proposal_kl=proposal_kl,
        support_mass=logq.logsumexp(1).exp(),
        relative_variance=relative_var,
        iid_relative_variance=(1 - rate) / rate,
        observed_hits=observed.sum(1).long(),
        is_estimate=(observed * weights).mean(1),
        is_standard_error=rate * (relative_var / draws).sqrt(),
    )


def distribution_summary(log_rate, freq, train_counts, familiar, observed):
    absolute = (log_rate - freq.log()).abs()
    seen = train_counts > 0
    result = dict(
        distinct=len(freq),
        forward_nll_nats=float(-freq @ log_rate),
        entropy_nats=float(-freq @ freq.log()),
        forward_kl=float(freq @ (freq.log() - log_rate)),
        observed_support_mass=float(log_rate.exp().sum()),
        unobserved_in_train=int((~seen).sum()),
        test_mass_unobserved_in_train=float(freq[~seen].sum()),
        predicted_mass_on_those_events=float(log_rate[~seen].exp().sum()),
    )
    for name, mask in [
        ("all", seen | ~seen),
        ("seen", seen),
        ("unseen", ~seen),
        ("new_combination", ~seen & familiar),
        ("new_token_at_position", ~familiar),
        ("singleton", observed == 1),
    ]:
        if mask.any():
            err = absolute[mask]
            result[name] = dict(
                events=int(mask.sum()),
                reference_mass=float(freq[mask].sum()),
                predicted_mass=float(log_rate[mask].exp().sum()),
                median_abs_log_error=float(err.quantile(0.5)),
                within_factor_two=float(
                    (err <= torch.log(err.new_tensor(2.0))).double().mean()
                ),
            )
    return result


@torch.inference_mode()
def evaluate(model, bank, draws, mix, seed, forward_only=False, save_paths=None):
    gen = torch.Generator().manual_seed(seed)
    n, m = model.cfg.inputs, model.cfg.outputs
    key, count = bank["splits"]["test"][:, 1].unique(return_counts=True)
    prior = count.double() / count.sum()
    train = bank["splits"]["train"][:, 1]
    train_y = bank["tokens"][train, n:]
    x, y = bank["tokens"][key].split([n, m], dim=1)
    sampled = bank["meta"].get("task") == "sampled50"
    unseen = ~torch.isin(key, train)
    device = next(model.parameters()).device
    if sampled:
        from .sampled_eval import direct as score_chain, joint_factors

        x, row_x = torch.unique(x, dim=0, return_inverse=True)
        first = torch.zeros(len(x), dtype=torch.long).scatter_(
            0, row_x, torch.arange(len(key))
        )
        panel = bank["tape"][bank["prefix_index"][key[first]]]
        train_x = set(map(tuple, bank["tokens"][train, :n].tolist()))
        new_x = torch.tensor([tuple(a) not in train_x for a in x.tolist()])
        unseen = new_x[row_x]
        xlaw = torch.zeros(len(x), dtype=torch.float64).scatter_add_(0, row_x, prior)
        direct = score_chain(model, y)
        extra = torch.cat(
            [
                joint_factors(model, part.to(device)).cpu()
                for part in bank["tokens"][key].split(32)
            ]
        )
        joint = direct[:, -1] + extra.sum(1)
        if save_paths is not None:
            with save_paths.open("xb") as f:
                torch.save(
                    dict(
                        keys=key,
                        output_log_rates=direct,
                        input_log_conditionals=extra,
                        log_joint=joint,
                    ),
                    f,
                )
    else:
        panel = bank["tape"][key]
        xlaw = prior
        new_x = unseen
        direct = torch.cat(
            [model.log_rates(chunk.to(device)).cpu() for chunk in y.split(64)]
        )
    summary = dict(
        test_draws=int(count.sum()),
        distinct_inputs=len(x),
        distinct_inputs_unseen_in_train=int(new_x.sum()),
        draws_unseen_in_train=int(count[unseen].sum()),
        input_entropy=float(-xlaw @ xlaw.log()),
        depths={},
    )
    if sampled:
        summary.update(
            task="sampled50",
            joint_response_nats_per_token=float(-prior @ joint / (n + m)),
            continuation_nats_per_token=float(-prior @ direct[:, -1] / m),
            response_length=n + m,
            event_table_max_length=3,
        )
    if not forward_only:
        # The same fitted model with no output evidence separates learning
        # a proposal for common inputs from actually using the query.
        log_prior = inverse(model, x, panel, y[:1, :0])[0]
        summary["input_nll_nats"] = float(-xlaw @ log_prior)
        null_proposal = (1 - mix) * log_prior.softmax(0) + mix * xlaw
    rows = []
    for k in range(1, m + 1):
        events, group = torch.unique(y[:, :k], dim=0, return_inverse=True)
        hit = torch.arange(len(events))[:, None] == group[None, :]
        observed = hit.long() @ count
        rate = hit.double() @ prior
        logp = direct[hit.long().argmax(1), k - 1]
        torch.testing.assert_close(logp[group], direct[:, k - 1], rtol=2e-5, atol=1e-5)
        table = Counter(map(tuple, train_y[:, :k].tolist()))
        train_counts = torch.tensor([table[tuple(e)] for e in events.tolist()])
        familiar = torch.stack(
            [torch.isin(events[:, j], train_y[:, j]) for j in range(k)], dim=1
        ).all(1)
        depth = distribution_summary(logp, rate, train_counts, familiar, observed)
        depth["output_nats_per_token"] = depth["forward_nll_nats"] / k
        if unseen.any():
            depth["unseen_input_nats_per_token"] = float(
                -(direct[unseen, k - 1] * prior[unseen]).sum() / prior[unseen].sum() / k
            )
        metrics = {}
        if sampled and k > 3:
            summary["depths"][str(k)] = depth
            continue
        if not forward_only:
            logq = inverse(model, x, panel, events)
            if sampled:
                # Empirical P(X,Y_prefix) retains all sampled continuations for each X.
                joint_mass = torch.zeros(len(events), len(x), dtype=torch.float64)
                joint_mass.index_put_((group, row_x), prior, accumulate=True)
                success = (joint_mass / xlaw).clamp(0, 1)
                joint_entropy = float(
                    -torch.special.xlogy(joint_mass, joint_mass).sum()
                )
            else:
                success = hit
                joint_mass = hit * prior
                joint_entropy = summary["input_entropy"]
            metrics = proposal_stats(xlaw, success, logq, mix, draws, gen)
            truth = joint_mass / rate[:, None]
            metrics["blind_relative_variance"] = relative_variance(
                xlaw, success.double(), null_proposal
            )
            metrics["conditioning_gain_nats"] = (truth * (logq - log_prior)).sum(1)
            backward = float(-(logq * joint_mass).sum())
            delta = depth["forward_nll_nats"] + backward - joint_entropy
            kl = float(rate @ metrics["posterior_kl"])
            if abs(delta - depth["forward_kl"] - kl) > 1e-7:
                raise ArithmeticError("Joint KL decomposition failed")
            depth.update(
                joint_entropy_nats=joint_entropy,
                backward_nll_nats=backward,
                conditioning_gain_nats=summary["input_nll_nats"] - backward,
                better_than_blind=int(
                    (
                        metrics["relative_variance"]
                        < metrics["blind_relative_variance"]
                    ).sum()
                ),
                posterior_kl=kl,
                joint_kl=delta,
                mean_proposal_hit=float(metrics["hit_probability"].mean()),
                mean_raw_hit=float(metrics["raw_hit_probability"].mean()),
                median_support_mass=float(metrics["support_mass"].quantile(0.5)),
                mean_iid_hit=float(rate.mean()),
                better_than_iid=int(
                    (
                        metrics["relative_variance"] < metrics["iid_relative_variance"]
                    ).sum()
                ),
            )
        for i, event in enumerate(events.tolist()):
            rows.append(
                dict(
                    length=k,
                    query=" ".join(map(str, event)),
                    train_hits=int(train_counts[i]),
                    tokens_seen_at_positions=bool(familiar[i]),
                    test_hits=int(observed[i]),
                    reference=float(rate[i]),
                    log_direct=float(logp[i]),
                    direct=float(logp[i].exp()),
                    **{key: values[i].item() for key, values in metrics.items()},
                )
            )
        summary["depths"][str(k)] = depth
        print(
            f"Length {k} | {len(events)} events | "
            f"{depth['output_nats_per_token']:.5f} nats/token | "
            f"{depth['unobserved_in_train']} unseen",
            flush=True,
        )
    return summary, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--seed", type=int, default=78213)
    p.add_argument("--mix", type=float, default=0.1)
    p.add_argument("--forward-only", action="store_true")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    data = load_bank(args.bank)
    saved = torch.load(args.run / "best.pt", weights_only=True, map_location="cpu")
    check_bank(data, saved)
    result, events = evaluate(
        Estimator.restore(saved, args.device),
        data,
        args.draws,
        args.mix,
        args.seed,
        args.forward_only,
        save_paths=args.run / "paths.pt",
    )
    result.update(
        checkpoint_step=saved["step"],
        prompt_id=data["meta"]["prompt_id"],
        draws=args.draws,
        seed=args.seed,
        defensive_prior_weight=args.mix,
        forward_only=args.forward_only,
    )
    with (args.run / "events.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=events[0])
        writer.writeheader()
        writer.writerows(events)
    with (args.run / "metrics.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
