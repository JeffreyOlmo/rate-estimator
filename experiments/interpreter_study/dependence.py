"""Fresh paired block exchanges at fixed token multisets. See DEPENDENCE.md."""

import json
import numpy as np
import torch

from .real_data import log_factors, sample, mixture, assets
from .common import generator, readpt, save_json, safe, sha, PAIR
from .dual import Config
from .gelu import relpath, dataset, build
from .evaluation import isolated, backoff, oracle, output_arrays

CUTS = (1, 4, 7)


def crossed(rows, cuts=CUTS):
    if (
        rows.ndim != 3
        or rows.shape[1] != 2
        or any(k < 1 or k >= rows.shape[2] for k in cuts)
    ):
        raise ValueError("Check the response shape and the cuts")
    return torch.stack(
        [rows]
        + [torch.cat((rows[:, :, :k], rows.flip(1)[:, :, k:]), dim=-1) for k in cuts]
    )


def make_rows(subject, x, m, pairs, g):
    q = []
    bad = 0
    for _ in range(8):
        need = pairs - sum(a.size(1) for a in q)
        if need == 0:
            break
        prompt = x[torch.randint(len(x), (2 * need,), device=x.device, generator=g)]
        draw = sample(subject, prompt, m, g)
        panel = crossed(draw[:, -m:].reshape(need, 2, m))
        ok = safe(draw).view(-1, 2).all(1)
        ok &= safe(panel.reshape(-1, m)).reshape(len(panel), need, 2).all((0, 2))
        ok &= ~((x[:, -1] == PAIR[0]).any() & (panel[..., 0] == PAIR[1]).any((0, 2)))
        bad += int((~ok).sum())
        q.append(panel[:, ok])
    result = torch.cat(q, dim=1)
    assert result.size(1) == pairs
    return result, bad


@torch.no_grad()
def run(stage, out, config, commit):
    selections = []
    for name in config.get("arms", []):
        folder = relpath(out, name)
        assert (folder / "complete.json").exists()
        chosen = json.loads((folder / "selection.json").read_text())
        assert chosen["config"]["data"] == config["data"]
        selections.append(
            dict(name=name, step=chosen["best_step"], sha=sha(folder / "best.pt"))
        )
    save_json(out / "locked.json", selections)
    commit()
    teacher, _ = assets()
    banks = dataset(out, dict(data=config["data"]), ["support", "train"])
    report = {}
    if config.get("reference"):
        src = relpath(out, config["reference"])
        assert (src / "complete.json").is_file()
        ref = json.loads((src / "diagnostic.json").read_text())
        file = src / "metrics-swaps.npz"
        assert sha(file) == ref["sha"] and ref["data"] == config["data"]
        with np.load(file, allow_pickle=False) as f:
            panel = torch.as_tensor(f["queries"], device="cuda")
    else:
        items = []
        meta = []
        for i, b in enumerate(banks):
            n, m = b["n"], b["m"]
            x = b["support"]
            assert m == 8 and safe(x).all()
            seed = config["seed"] + i * 123
            raw, bad = make_rows(teacher, x, m, config["pairs"], generator(seed))
            q = raw.reshape(-1, m)
            terms = []
            for ix in torch.arange(len(q) * len(x), device=x.device).split(256):
                terms.append(
                    log_factors(teacher, x[ix % len(x)], q[ix // len(x)]).cumsum(1)
                )
            logp = torch.cat(terms).view(len(q), len(x), m)
            exact = mixture(logp)
            reset = oracle(logp)
            if not torch.allclose(oracle(logp, logp), exact, atol=1e-8, rtol=1e-8):
                raise ValueError("Failed to recover exact mixture")
            count = backoff(b["train"][:, n:], q).sum(1).reshape(raw.shape[:-1])
            items.append(
                dict(
                    queries=raw,
                    truth=exact[:, -1].reshape(raw.shape[:-1]),
                    reset=reset[:, -1].reshape(raw.shape[:-1]),
                    count=count,
                )
            )
            meta.append(
                dict(law=b["law"], seed=seed, rejected_pairs=bad, pairs=raw.size(1))
            )
            print("Scored", b["law"], meta[-1], flush=True)
        file = out / "metrics-swaps.npz"
        output_arrays(file, items)
        report["reference"] = dict(data=config["data"], sha=sha(file), meta=meta)
        save_json(out / "diagnostic.json", report["reference"])
        commit()
        panel = torch.stack([v["queries"] for v in items])
    for sel in selections:
        path = relpath(out, sel["name"]) / "best.pt"
        assert sha(path) == sel["sha"]
        saved = readpt(path)
        assert saved["step"] == sel["step"]
        model = build(Config.from_checkpoint(saved["spec"]), saved["cfg"], teacher)
        model.load_state_dict(saved["model"])
        model.eval()
        items = []
        for b, raw in zip(banks, panel, strict=True):
            n, m = b["n"], b["m"]
            x = b["support"][:1]
            words = raw.reshape(-1, m)
            ids = torch.cat((x.expand(len(words), -1), words), 1)
            assert safe(ids).all()
            law = torch.tensor([b["id"]], device="cuda")
            lp = torch.cat([isolated(model, part, law, n) for part in ids.split(256)])
            items.append(dict(pred=lp.sum(1).reshape(raw.shape[:-1])))
        dest = out / f'metrics-{sel["name"]}.npz'
        output_arrays(dest, items)
        report[sel["name"]] = dict(**sel, result_sha=sha(dest))
        print("Scored", sel["name"], flush=True)
    return report


def contrast(x):
    # [laws, observed and rearranged panels, pairs, two outcomes]
    return x[:, 0:1].sum(-1) - x[:, 1:].sum(-1)


def risks(t, q):
    from scipy.special import expit

    # Average display-order cross entropy on each unordered pair.
    g = expit(t) * np.logaddexp(-q, 0) + expit(-t) * np.logaddexp(q, 0)
    h = expit(t) * np.logaddexp(-t, 0) + expit(-t) * np.logaddexp(t, 0)
    return g - h


def summaries():
    from .analysis import completed, table, as_array, LAWS, LOG10
    from .comparisons import draws
    from .novelty import pair_probabilities

    saved = list(completed(["dependence"]))
    if not saved:
        return
    root, _, info = next(row for row in saved if "reference" in row[2])
    data = as_array(root / "metrics-swaps.npz", info["reference"]["sha"])
    t = data["truth"]
    C = contrast(t)
    for j in range(1, 4):
        np.testing.assert_array_equal(
            np.sort(data["queries"][:, j], axis=2),
            np.sort(data["queries"][:, 0], axis=2),
        )
    rows, laws, match = [], [], []
    models = {k: data[k] for k in ("truth", "reset", "count")}
    for folder, spec, info in saved:
        if folder != root:
            assert spec["config"]["reference"] == root.name
        for name, rec in info.items():
            if name == "reference":
                continue
            assert name not in models
            models[name] = as_array(folder / f"metrics-{name}.npz", rec["result_sha"])[
                "pred"
            ]
    for i, cut in enumerate(CUTS):
        x = C[:, i]
        counts = draws(len(x))
        y = t[:, [0, i + 1]].reshape(len(x), 2, -1) / LOG10
        kind = np.broadcast_to(np.arange(2)[None, :, None], y.shape)
        paired = pair_probabilities(
            y.reshape(len(x), -1), kind.reshape(len(x), -1), 0.1
        )
        ai, aj, ak = paired.T
        yflat = y.reshape(len(x), -1)
        for k, q in list(models.items()) + [("independent", None)]:
            z = np.zeros_like(x) if q is None else contrast(q)[:, i]
            stats = dict(
                true_contrast=x,
                model_contrast=z,
                abs_error=np.abs(z - x),
                pair_kl=risks(x, z),
                sign_agreement=(z * x > 0).astype(float) + 0.5 * (z * x == 0),
                signed_gap=(z - x) / (2 * LOG10),
            )
            if q is not None:
                e = (q - t) / LOG10
                stats.update(natural=e[:, 0].mean(-1), exchanged=e[:, i + 1].mean(-1))
                np.testing.assert_allclose(
                    stats["natural"] - stats["exchanged"],
                    stats["signed_gap"],
                    atol=1e-10,
                )
                err = e[:, [0, i + 1]].reshape(len(x), -1)
                for a in [None, *np.unique(ai)]:
                    use = ai == a if a is not None else ai >= 0
                    d = err[ai, aj][use] - err[ai, ak][use]
                    if d.size:
                        match.append(
                            dict(
                                run=k,
                                law=LAWS[a] if a is not None else "all",
                                cut=cut,
                                n=len(d),
                                mean_abs_distance=np.abs(yflat[ai, aj] - yflat[ai, ak])[
                                    use
                                ].mean(),
                                difference=d.mean(),
                                lower=(d < 0).mean(),
                            )
                        )
            for a, law in enumerate(LAWS):
                laws.append(
                    dict(
                        run=k,
                        law=law,
                        cut=cut,
                        n=len(x[a]),
                        fraction=z[a].mean() / x[a].mean(),
                        **{name: arr[a].mean() for name, arr in stats.items()},
                    )
                )
            dist = (counts @ z.mean(-1)) / (counts @ x.mean(-1))
            low, high = np.quantile(dist, [0.025, 0.975])
            rows.append(
                dict(
                    run=k,
                    cut=cut,
                    n=x.size,
                    fraction=z.mean() / x.mean(),
                    low=low,
                    high=high,
                    **{name: arr.mean() for name, arr in stats.items()},
                )
            )
    table("dependence", rows)
    table("dependence_by_law", laws)
    table("exchange_matched", match)
