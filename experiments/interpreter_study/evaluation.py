"""Evaluate frozen selections. No backpropagation or checkpoint choice here."""

import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .common import safe, sha, readpt, save_json, save_pt, PAIR
from .dual import Config, full_logp, fingerprint
from .gelu import relpath, dataset, build
from .real_data import NATIVE, mixture, assets, tape


def backoff(train, query, vocab=NATIVE):
    """Interpolated ordered suffix counts, separately at each position."""
    paths = train.tolist()
    requested = query.tolist()
    result = []
    for j in range(query.size(1)):
        freq = Counter(p[j] for p in paths)
        p = np.array([(freq[y[j]] + 1 / vocab) / (len(paths) + 1) for y in requested])
        for d in range(1, min(3, j) + 1):
            numer = Counter(tuple(y[j - d : j + 1]) for y in paths)
            denom = Counter(tuple(y[j - d : j]) for y in paths)
            a = np.array([numer[tuple(y[j - d : j + 1])] for y in requested])
            b = np.array([denom[tuple(y[j - d : j])] for y in requested])
            p = (a + 5 * p) / (b + 5)
        result.append(np.log(p))
    return np.stack(result, 1)


def variances(by_input, score, defensive=0.1):
    """Each row specifies log h(x) and an unnormalized log proposal on uniform support."""
    assert 0 < defensive <= 1 and by_input.shape == score.shape
    n = by_input.size(-1)
    lp = by_input.double()
    logp = lp.logsumexp(-1) - math.log(n)
    post = lp.softmax(-1)
    proposal = (1 - defensive) * score.double().softmax(-1) + defensive / n
    forced = ((post - proposal).square() / proposal).sum(-1)
    # Return the variance ratio against ordinary one-draw success sampling.
    # Work with p Var[W]/p^2 so tiny p never needs to be inverted.
    prob = logp.exp()
    indicator = ((post / proposal).mean(-1) - prob) / (1 - prob).clamp_min(1.0e-16)
    return torch.stack((forced, indicator), -1)


def residual_variance(true_lp, proxy_lp, score, defensive=0.1):
    """Use a cheap learned likelihood as a control variate with known support sum."""
    n = true_lp.size(1)
    q = (1 - defensive) * score.double().softmax(1) + defensive / n
    scale = true_lp.double().logsumexp(1, keepdim=True)
    residual = (true_lp.double() - scale).exp() - (proxy_lp.double() - scale).exp()
    # Relative error under a single proposal draw. The integrated proxy
    # supplies the nonrandom part. The target normalizer is for scoring only.
    centered = residual / q - residual.sum(1, keepdim=True)
    return (q * centered.square()).sum(1)


def joint_variances(model, x, q, law, local, reference, with_inverse):
    if with_inverse:
        prior = input_scores(model, x, q[:1], law, 0)
    out = []
    for horizon in (1, 4, 8):
        truth = reference[:, :, horizon - 1]
        proxy = local[:, :, horizon - 1]
        options = [proxy * 0, proxy, 0.5 * proxy]
        if with_inverse:
            inv = input_scores(model, x, q, law, horizon) - prior
            blend = torch.logaddexp(proxy.log_softmax(1), inv.log_softmax(1))
            options.extend((inv, blend))
        moments = []
        for z in options:
            ordinary = variances(truth, z)
            control = residual_variance(truth, proxy, z)
            moments.append(torch.cat([ordinary, control[:, None]], 1))
        out.append(torch.stack(moments, 1))
    return torch.stack(out, 1)


def input_scores(model, x, q, law, horizon, ar=False):
    """Log posterior scores at every support point, with the output prefix revealed."""
    n = x.shape[1]
    m = q.shape[1]
    pos = torch.arange(n + m, device=x.device)[None]
    if ar:
        scores = []
        for pair in torch.arange(len(x) * len(q), device=x.device).split(1024):
            xy = torch.cat((x[pair % len(x)], q[pair // len(x)]), 1)
            a = torch.zeros(len(xy), device=x.device, dtype=torch.float64)
            for j in range(n):
                mask = ((pos >= j) & (pos < n)) | (pos >= n + horizon)
                h = model(xy, mask.expand_as(xy), law)[:, j]
                a += model.head.logp(h, xy[:, j]).double()
            scores.append(a)
        return torch.cat(scores).reshape(len(q), len(x))
    scores = []
    for y in q.split(12):
        ids = torch.cat((x[:1].expand(len(y), n), y), 1)
        mask = ((pos < n) | (pos >= n + horizon)).expand_as(ids)
        h = model(ids, mask, law)[:, :n]
        # Expand only IDs that actually occur at a fixed prompt position.
        # Gathering from [C,n,V] avoids a projection for every identity.
        logq = full_logp(model.head, h)
        ids = x.T[None].expand(len(y), -1, -1)
        scores.append(logq.gather(2, ids).double().sum(1))
    return torch.cat(scores)


def local_product(model, x, q, law, subject=None):
    """One-step conditionals at fixed x over all prompts. No hidden-prompt activations."""
    n = x.size(1)
    m = q.size(1)
    pos = torch.arange(n + m, device=x.device)[None]
    result = []
    for pair in torch.arange(len(x) * len(q), device=x.device).split(512):
        xy = torch.cat((x[pair % len(x)], q[pair // len(x)]), 1)
        assert safe(xy).all()
        native = None if subject is None else tape(subject, xy[:, :-1])
        terms = []
        for j in range(m):
            length = n + j + 1 if model.cfg.outputs == 1 else n + m
            ids = xy[:, :length]
            mask = (pos[:, :length] >= n + j).expand_as(ids)
            trace = native if native is None else native[:, :, : length - 1]
            h = model(ids, mask, law, trace)[:, n + j]
            terms.append(model.head.logp(h, xy[:, n + j]))
        result.append(torch.stack(terms, 1).double().cumsum(1))
    return torch.cat(result).reshape(len(q), len(x), m)


def isolated(model, xy, law, n):
    if model.cfg.outputs > 1:
        return model.score_factors(xy, law)
    # The target remains the single terminal query at every step.
    out = []
    for j in range(n, xy.shape[1]):
        ids = xy[:, : j + 1]
        pos = torch.arange(j + 1, device=xy.device)[None]
        mask = ((pos < n) | (pos == j)).expand_as(ids)
        h = model(ids, mask, law)[:, j]
        out.append(model.head.logp(h, xy[:, j]))
    return torch.stack(out, 1).double()


def tape_effect(model, xy, law, n, subject, access):
    # Hold the visible token IDs fixed. Replace only the prompt that generated
    # the activation states, keeping the later query tokens the same.
    wrong = xy.clone()
    wrong[:, :n] = xy[:, :n].roll(1, dims=0)
    ok = safe(wrong)
    wrong = torch.where(ok[:, None], wrong, xy)

    def states(ids):
        if access == "fingerprint":
            return fingerprint(ids[:, :-1], 512)
        if access == "none":
            return None
        z = tape(subject, ids[:, :-1])
        return z.roll(2, dims=1) if access == "shuffle" else z

    choices = [None, states(xy), states(wrong)]
    pos = torch.arange(xy.shape[1], device=xy.device)[None]
    losses = []
    for j in range(n, xy.shape[1]):
        length = j + 1 if model.cfg.outputs == 1 else xy.size(1)
        ids = xy[:, :length]
        hidden = (pos[:, :length] >= j).expand_as(ids)
        vals = []
        for trace in choices:
            h = model(
                ids, hidden, law, None if trace is None else trace[:, :, : length - 1]
            )[:, j]
            vals.append(-model.head.logp(h, xy[:, j]))
        losses.append(torch.stack(vals, 1))
    return torch.stack(losses, 1), ok


def consistency(model, xy, law, n, forward):
    """True-path mean reconstruction CE and disagreement of two autoregressive orders."""
    m = xy.size(1) - n
    pos = torch.arange(n + m, device=xy.device)[None]

    def at(j, mask):
        h = model(xy, mask.expand_as(xy), law)[:, j]
        return model.head.logp(h, xy[:, j]).double()

    swaps = []
    for j in range(n, n + m - 1):
        mask = (pos < n) | (pos >= j)
        alt = at(j + 1, mask) + at(j, mask & (pos != j + 1))
        swaps.append(alt - forward[:, j - n : j - n + 2].sum(1))
    before = torch.stack([at(i, pos >= i) for i in range(n)], 1)
    after = torch.stack([at(i, (pos >= i) & (pos < n)) for i in range(n)], 1)
    known = torch.stack([at(j, pos >= j) for j in range(n, n + m)], 1)
    bayes = (before - after).sum(1) + (known - forward).sum(1)
    return dict(
        swap=torch.stack(swaps, 1),
        bayes=bayes,
        x_prior=-before.mean(1),
        x_post=-after.mean(1),
        known=-known.mean(1),
    )


def choose(kind, sizes):
    return torch.cat(
        [(kind == j).nonzero().view(-1)[:limit] for j, limit in enumerate(sizes)]
    )


def random_quadrature(by_input, seed):
    # Independent draws with replacement, using the same nested sample for each budget.
    n, r, _ = by_input.shape
    g = torch.Generator(device=by_input.device).manual_seed(seed)
    idx = torch.randint(r, (n, 128), device=by_input.device, generator=g)
    arr = by_input.gather(1, idx[..., None].expand(-1, -1, by_input.shape[2]))
    return torch.stack([mixture(arr[:, :j]) for j in (1, 4, 16, 64, 128)], 1)


def tune_proposal(score, likelihood):
    grid = torch.tensor(
        [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2],
        device=score.device,
        dtype=torch.float64,
    )
    objective = torch.stack(
        [variances(likelihood, b * score)[:, 0].mean() for b in grid]
    )
    return grid[objective.argmin()]


def posterior(model, x, ref, law, ar, dev=None):
    by_input, q, kind = ref["log_by_input"], ref["q"], ref["kind"]
    select = choose(kind, (8, 4, 4)) if ar else torch.arange(len(q), device=x.device)
    prior = input_scores(model, x, q[:1], law, 0, ar)
    items = []
    betas = []
    for horizon in (1, 4, 8) if not ar else (8,):
        if dev is not None:
            z = input_scores(model, x, dev["q"], law, horizon, ar) - prior
            beta = tune_proposal(z, dev["lp"][:, :, horizon - 1])
            betas.append(beta)
        raw = input_scores(model, x, q[select], law, horizon, ar)
        lp = by_input[select, :, horizon - 1]
        optimal = 0.5 * lp  # optimal for the sampled-indicator estimator
        candidates = (raw * 0, raw, raw - prior, optimal)
        if dev is not None:
            candidates += ((raw - prior) * beta,)
        items.append(torch.stack([variances(lp, v) for v in candidates], 1))
    return select, torch.stack(items, 1), torch.stack(betas) if betas else None


def output_arrays(filename, records):
    keys = records[0].keys()
    assert all(set(r) == set(keys) for r in records)

    def numpy(a):
        return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)

    out = {k: np.stack([numpy(r[k]) for r in records]) for k in keys}
    if any(a.dtype.kind == "f" and not np.isfinite(a).all() for a in out.values()):
        raise FloatingPointError(str(filename))
    np.savez_compressed(filename, **out)


def load_reference(out, config, b):
    base = relpath(out, config["reference"])
    assert (base / "complete.json").is_file()
    path = base / (b["law"] + "-reference.pt")
    assert sha(path) == json.loads((base / "data.json").read_text())[b["law"]]["sha256"]
    assert (
        json.loads((base / "manifest.json").read_text())["config"]["data"]
        == config["data"]
    )
    return readpt(path, "cuda")


def oracle(lp, generation=None):
    """Bayes-optimal direct factors under a given forcing process g(y|x).

    lp is the true cumulative log P(y|x). A null generation input denotes
    context independent of x. This is a population diagnostic for forced
    prefixes with positive support, before filtering any prohibited paths.
    """
    steps = torch.diff(lp, dim=-1, prepend=torch.zeros_like(lp[..., :1]))
    mask = torch.zeros_like(lp)
    if generation is not None:
        mask[..., 1:] = generation[..., :-1]
    factors = (steps + mask.log_softmax(1)).logsumexp(1)
    return factors.cumsum(1)


def baseline(out, banks, refs, alternative=False):
    from .real_data import log_factors, check_causality

    native, _ = assets()
    if alternative:
        from .real_data import load_second

        second, _ = load_second()
    arr = []
    for b, ref in zip(banks, refs):
        n = b["n"]
        q = ref["q"]
        test = b["test"][:, n:]
        both = torch.cat((q, test), 0)
        back = backoff(b["train"][:, n:], both)
        lp = ref["log_by_input"]
        subject_nll = torch.cat(
            [-log_factors(native, r[:, :n], r[:, n:]) for r in b["test"].split(256)]
        )
        torch.testing.assert_close(
            oracle(lp, lp), ref["truth"], atol=1.0e-10, rtol=1.0e-10
        )
        extra = {}
        # Separate development likelihoods for one-dimensional temperature choice.
        rows = b["dev"][1024:1088, n:]
        x = b["support"]
        valid = safe(rows) & ~((rows[:, 0] == PAIR[1]) & (x[:, -1] == PAIR[0]).any())
        rows = rows[valid]
        held = []
        for pair in torch.arange(len(rows) * len(x), device=x.device).split(256):
            held.append(
                log_factors(native, x[pair % len(x)], rows[pair // len(x)]).cumsum(1)
            )
        held = torch.cat(held).view(len(rows), len(x), -1)
        save_pt(out / (b["law"] + "-tune.pt"), dict(q=rows.cpu(), lp=held.cpu()))
        if alternative:
            x = b["support"]
            check_causality(second, b["train"][:2, :n], b["train"][:2, n:])
            g = torch.empty_like(lp)
            for pair in torch.arange(len(q) * len(x), device=x.device).split(256):
                ix, iy = pair % len(x), pair // len(x)
                g[iy, ix] = log_factors(second, x[ix], q[iy]).cumsum(1)
            extra["oracle_other"] = oracle(lp, g)
            print("checked counterfactual generation", b["law"], flush=True)
        arr.append(
            dict(
                kind=ref["kind"],
                query=q,
                truth=ref["truth"],
                subject_nll=subject_nll,
                oracle_independent=oracle(lp),
                ess=(1 / lp.softmax(1).square().sum(1)),
                seen=ref["train_count"],
                first_occurrences=torch.bincount(b["train"][:, n], minlength=NATIVE),
                output_occurrences=torch.bincount(
                    b["train"][:, n:].flatten(), minlength=NATIVE
                ),
                first=ref["first"],
                count=back[: len(q)].cumsum(1),
                count_nll=-back[len(q) :],
                mc=random_quadrature(ref["log_by_input"], b["id"] + 756341),
                **extra,
            )
        )
    output_arrays(out / "metrics-baseline.npz", arr)


@torch.no_grad()
def score(out, config, commit):
    selections = []
    for arm in config["arms"]:
        args = {"name": arm} if isinstance(arm, str) else arm
        folder = relpath(out, args["name"])
        assert (folder / "complete.json").exists()
        chosen = json.loads((folder / "selection.json").read_text())
        key = args.get("step")
        file = folder / (f"at-{key}.pt" if key else "best.pt")
        if key == "last":
            file = folder / "last.pt"
            key = chosen["trained"]
        if key and key > chosen["trained"]:
            if not args.get("if_reached"):
                raise ValueError("Unavailable checkpoint")
            continue
        assert chosen["config"]["data"] == config["data"]
        selections.append(
            dict(
                name=folder.name,
                step=key or chosen["best_step"],
                file=file.name,
                sha=sha(file),
                options=args,
            )
        )
    save_json(out / "locked.json", selections)
    commit()
    exact = bool(config.get("reference"))
    banks = dataset(
        out,
        dict(data=config["data"]),
        ["test", "support", "train", "dev"] if exact else ["test"],
    )
    refs = [load_reference(out, config, b) for b in banks] if exact else [None] * 8
    if config.get("conditional"):
        from .conditional import load_conditional, marginalized_kl

        assert exact
        for b, ref in zip(banks, refs, strict=True):
            ref["conditional"] = load_conditional(out, config, b, ref)
    if config.get("baseline"):
        baseline(out, banks, refs, config.get("alternative", False))
        commit()
    if config.get("novelty"):
        from .novelty import measure

        measure(out / "metrics-novelty.npz", banks, refs, NATIVE)
        commit()
    teacher = None
    report = {}
    for a in selections:
        t = time.monotonic()
        key = a["name"]
        opts = a["options"]
        if opts.get("step"):
            key += "-at-" + str(a["step"])
        saved = readpt(relpath(out, a["name"]) / a["file"])
        assert saved["step"] == a["step"]
        if a["file"] == "last.pt":
            saved["spec"] = json.loads(
                (relpath(out, a["name"]) / "settings.json").read_text()
            )["spec"]
        cfg = saved["cfg"]
        if (
            opts.get("trace") or opts.get("tape") or cfg.get("head") == "basis"
        ) and teacher is None:
            teacher, _ = assets()
        model = build(Config.from_checkpoint(saved["spec"]), cfg, teacher)
        model.load_state_dict(saved["model"])
        model.eval()
        records = []
        for b, ref in zip(banks, refs):
            n, m = b["n"], b["m"]
            law = torch.tensor([b["id"]], device="cuda")
            test = b["test"]
            fwd = torch.cat([isolated(model, xy, law, n) for xy in test.split(256)])
            first_ids = test[:1, : n + model.cfg.outputs]
            first = full_logp(
                model.head,
                model(first_ids, torch.ones_like(first_ids, dtype=torch.bool), law)[
                    0, n
                ],
            )
            assert abs(float(first.double().logsumexp(0))) < 1.0e-5
            torch.testing.assert_close(
                first[test[:, n]].double(), fwd[:, 0], atol=5.0e-5, rtol=1.0e-5
            )
            r = dict(test_nll=-fwd, first=first)
            if opts.get("tape"):
                r["tape"], r["tape_ok"] = tape_effect(
                    model, test[:256], law, n, teacher, cfg["access"]
                )
            if opts.get("aux", config.get("aux", False)):
                assert model.cfg.outputs == m
                r.update(consistency(model, test[:128], law, n, fwd[:128]))
            if exact:
                q = ref["q"]
                x = b["support"]
                dummy = torch.cat((x[:1].expand(len(q), n), q), 1)
                pred = isolated(model, dummy, law, n).cumsum(1)
                torch.testing.assert_close(
                    fwd[:128].cumsum(1), pred[:128], atol=0.0003, rtol=1.0e-5
                )
                p = ref["first"]
                r.update(pred=pred, kl_first=(p * (p.log() - first.double())).sum())
                if "conditional" in ref:
                    r["conditional_kl"] = marginalized_kl(
                        model, test[:128], law, n, ref["conditional"], fwd[:128]
                    )
                    torch.testing.assert_close(
                        r["conditional_kl"][:, 0].mean(),
                        r["kl_first"],
                        rtol=2e-5,
                        atol=2e-5,
                    )
                if opts.get("posterior", config.get("posterior", False)):
                    tune = None
                    if config.get("tune"):
                        tune = readpt(
                            relpath(out, config["tune"]) / (b["law"] + "-tune.pt"),
                            "cuda",
                        )
                        rows = b["dev"][1024:1088, n:]
                        valid = safe(rows) & ~(
                            (rows[:, 0] == PAIR[1]) & (x[:, -1] == PAIR[0]).any()
                        )
                        torch.testing.assert_close(tune["q"], rows[valid])
                    r["post_idx"], r["post"], temps = posterior(
                        model, x, ref, law, False, tune
                    )
                    if temps is not None:
                        r["temperatures"] = temps
                if opts.get("ar", False):
                    r["ar_idx"], r["ar"], _ = posterior(model, x, ref, law, True)
                if opts.get("recursive", False):
                    ix = choose(ref["kind"], (32, 16, 8))
                    r["local_idx"] = ix
                    local = local_product(model, x, q[ix], law)
                    r["recursive"] = mixture(local)
                    r["joint_variance"] = joint_variances(
                        model,
                        x,
                        q[ix],
                        law,
                        local,
                        ref["log_by_input"][ix],
                        "post" in r,
                    )
                    if opts.get("trace", False):
                        assert cfg["access"] == "native"
                        r["traced"] = mixture(
                            local_product(model, x, q[ix], law, teacher)
                        )
            else:
                marker = json.loads(Path("/study/marker.json").read_text())
                assert marker["output_id"] == len(first) - 1
                r.update(marker_truth=marker["greedy_endpoint_rates"][b["law"]])
                r["greedy_outputs"] = test[:, n:].int()
            records.append(
                {k: v.cpu() if torch.is_tensor(v) else v for k, v in r.items()}
            )
        path = out / ("metrics-" + key + ".npz")
        output_arrays(path, records)
        report[key] = dict(
            **a,
            seconds=time.monotonic() - t,
            result_sha=sha(path),
            nll=float(torch.stack([r["test_nll"].mean() for r in records]).mean()),
        )
        save_json(out / "evaluation.json", report)
        print("evaluated", key, round(report[key]["seconds"], 1), flush=True)
        commit()
    return report
