"""Exhaustive one-token marginal before five greedy tokens, at fixed Qwen step 256."""

import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.rare_arc.qwen import native
from .large_data import BASE
from .large_decode import endpoint, cached
from .greedy_bank import greedy

POOL = "checkpoint_grid_qwen_pile4m_1216b"
N = 32
TEMPS = (1.0, 0.5, 0.25)
SEED = 248327


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def select(out):
    root = out.parent / POOL
    manifest = json.loads((root / "manifest.json").read_text())
    path = root / "eval_00_inputs.pt"
    assert native.sha(path) == manifest["shards"]["eval_00"]
    x = load(path)
    # Only take the prefix and provenance. Selection uses no output labels.
    docs = set()
    prefixes = set()
    rows = []
    for i in np.random.default_rng(SEED).permutation(len(x)):
        y = x[i]
        doc = int(y[8])
        prefix = tuple(y[:7].tolist())
        if doc in docs or prefix in prefixes or prefix[-1] == native.PAIR[0]:
            continue
        assert native.safe(y[:7])
        docs.add(doc)
        prefixes.add(prefix)
        rows.append(dict(prefix=prefix, doc=doc, offset=int(y[9]), row=int(i)))
        if len(rows) == N:
            break
    assert len(rows) == N
    return dict(
        rows=rows,
        subject=BASE,
        checkpoint=256,
        seed=SEED,
        source=POOL,
        inputs=path.name,
        subject_sha256=manifest["subject_sha256"],
        sampling="uniform over selected prefixes, full model softmax within each prefix",
        temperatures=TEMPS,
        vocabulary=native.V,
        filter=list(native.PAIR),
        query_activations=False,
    )


@torch.no_grad()
def enumerate_one(out, i, commit):
    t0 = time.monotonic()
    row = json.loads((out / "prefixes.json").read_text())["rows"][i]
    dest = out / f"prefix_{i:02}.pt"
    report = out / f"status_{i:02}.json"
    if dest.exists() and report.exists():
        saved = json.loads(report.read_text())
        if saved.get("sha256") == native.sha(dest):
            return saved

    def publish(n, **kw):
        data = dict(i=i, paths=n, seconds=round(time.monotonic() - t0, 2), **kw)
        native.write(report, data)
        commit()
        return data

    lm = endpoint(out.parent)
    head = lm.embed_tokens.weight
    prefix = torch.tensor(row["prefix"], device="cuda", dtype=torch.long)
    h = lm(input_ids=prefix[None], use_cache=False).last_hidden_state[0, -1]
    z = F.linear(h, head).double()
    assert len(z) == native.V and torch.isfinite(z).all()
    draws = torch.arange(native.V, device="cuda")
    parts = []
    n = 0
    for j, us in enumerate(draws.split(1024)):
        p = torch.cat((prefix.expand(len(us), -1), us[:, None]), 1)
        seq = cached(lm, head, p)
        assert torch.equal(seq[:, 7], us)
        safe = native.safe(seq)
        parts.append(torch.cat((us[safe, None], seq[safe, 8:]), 1).int().cpu())
        n += len(us)
        if j in (0, 80, 160):
            publish(n)
    paths = torch.cat(parts)
    u = paths[:, 0].long()
    assert torch.all(u[1:] > u[:-1])
    retained = z.cpu()[u]
    missing = torch.ones(native.V, dtype=torch.bool)
    missing[u] = False
    loss = float(z.cpu().softmax(0)[missing].sum())
    # Spot-check independently against the uncached decoder.
    check = torch.randperm(len(u), generator=torch.Generator().manual_seed(SEED + i))[
        :128
    ]
    p = torch.cat((prefix.expand(len(check), -1), u[check, None].cuda()), 1)
    uncached = greedy(lm, head, p)[:, 8:].cpu()
    mismatch = int((uncached != paths[check, 1:]).any(1).sum())
    native.save(
        dest,
        dict(
            u=paths[:, 0].contiguous(),
            tokens=paths[:, 1:].contiguous(),
            logits=retained,
            logp=retained.log_softmax(0),
            prefix=prefix.cpu(),
        ),
    )
    return publish(
        n,
        sha256=native.sha(dest),
        excluded=int(missing.sum()),
        missing_mass=loss,
        checked=len(check),
        mismatch=mismatch,
    )


def grouped_logsumexp(logp, inv, k):
    # Stable even when the mass is far below the precision of a unit-scale sum.
    mx = np.full(k, -np.inf)
    np.maximum.at(mx, inv, logp)
    return mx + np.log(np.bincount(inv, weights=np.exp(logp - mx[inv]), minlength=k))


def summarize(logq):
    assert np.isfinite(logq).all() and abs(np.exp(logq).sum() - 1) < 1e-10
    return dict(
        min_log10=float(logq.min() / math.log(10)),
        max_probability=float(np.exp(logq.max())),
        total_mass=float(np.exp(logq).sum()),
        below={
            str(d): dict(
                n=int((logq < -d * math.log(10)).sum()),
                mass=float(np.exp(logq[logq < -d * math.log(10)]).sum()),
            )
            for d in [7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 100]
        },
    )


def aggregate(out, records, commit):
    manifest = json.loads((out / "prefixes.json").read_text())
    assert sorted(r["i"] for r in records) == list(range(N))
    paths = []
    for record in sorted(records, key=lambda a: a["i"]):
        path = out / f"prefix_{record['i']:02}.pt"
        assert native.sha(path) == record["sha256"] and record["paths"] == native.V
        x = load(path)
        assert x["prefix"].tolist() == manifest["rows"][record["i"]]["prefix"]
        assert len(x["u"]) + record["excluded"] == native.V
        assert native.safe(
            torch.cat(
                (
                    x["prefix"].int().expand(len(x["u"]), -1),
                    x["u"][:, None],
                    x["tokens"],
                ),
                1,
            )
        ).all()
        assert abs(x["logp"].exp().sum().item() - 1) < 1e-12
        paths.append(x)
    ys = torch.cat([x["tokens"] for x in paths]).numpy()
    codes = ys.view("V20").reshape(-1)
    _, idx, inv, cnt = np.unique(
        codes, return_index=True, return_inverse=True, return_counts=True
    )
    inv = inv.reshape(-1)
    log_rates = []
    stats = {}
    for t in TEMPS:
        lp = torch.cat(
            [(x["logits"] / t).log_softmax(0) for x in paths]
        ).numpy() - math.log(N)
        logq = grouped_logsumexp(lp, inv, len(idx))
        stats[str(t)] = summarize(logq)
        log_rates.append(torch.from_numpy(logq))
    target = out / "reference.pt"
    native.save(
        target,
        dict(
            tokens=torch.from_numpy(ys[idx]),
            path_counts=torch.from_numpy(cnt.astype(np.int32)),
            log_rates=torch.stack(log_rates, 1),
            temperatures=list(TEMPS),
            prefixes=torch.stack([x["prefix"] for x in paths]),
        ),
    )
    # Compact, locally reusable representation. Exactly one row per retained (prefix,u) path.
    archive = out / "paths.pt"
    native.save(
        archive,
        dict(
            prefixes=torch.stack([x["prefix"] for x in paths]),
            lengths=torch.tensor([len(x["u"]) for x in paths]),
            input_ids=torch.cat([x["u"] for x in paths]),
            logp=torch.cat([x["logp"] for x in paths]),
            event_ids=torch.from_numpy(inv.astype(np.int32)),
        ),
    )
    manifest.update(
        workers=records,
        paths=N * native.V,
        retained=len(ys),
        distinct=len(idx),
        decoder_checks=sum(r["checked"] for r in records),
        decoder_differences=sum(r["mismatch"] for r in records),
        excluded=sum(r["excluded"] for r in records),
        excluded_mass=sum(r["missing_mass"] for r in records) / N,
        worker_seconds=sum(r["seconds"] for r in records),
        reference_sha256=native.sha(target),
        paths_sha256=native.sha(archive),
        stats=stats,
    )
    native.write(out / "manifest.json", manifest)
    commit()
    return {
        k: v
        for k, v in manifest.items()
        if k
        in [
            "paths",
            "distinct",
            "excluded",
            "worker_seconds",
            "decoder_differences",
            "stats",
        ]
    }


@torch.no_grad()
def audit(out, commit, device="cuda"):
    """Check the smallest rates under an independent forward pass and quantify decoder sensitivity."""
    print("Starting reference check", device, flush=True)
    meta = json.loads((out / "manifest.json").read_text())
    ref = load(out / "reference.pt")
    paths = load(out / "paths.pt")
    assert meta["excluded"] == 0
    small = ref["log_rates"].topk(1024, dim=0, largest=False).indices
    rare_ids = small.flatten().unique()
    flag = torch.zeros(len(ref["tokens"]), dtype=torch.bool)
    flag[rare_ids] = True
    take = flag[paths["event_ids"].long()].nonzero().flatten()
    prefix_ids = take // native.V
    u = paths["input_ids"][take]
    x = torch.cat([paths["prefixes"][prefix_ids], u[:, None]], 1).long()
    predicted = ref["tokens"][paths["event_ids"][take].long()].long()
    if device == "cpu":
        from .qwen_grid import tower

        torch.set_num_threads(12)
        lm = tower(False, device="cpu").requires_grad_(False)
        lm.load_state_dict(load(out.parent / BASE / "qwen_final.pt")["model"])
    else:
        lm = endpoint(out.parent)
    head = lm.embed_tokens.weight.detach()
    uncached = torch.cat(
        [
            greedy(lm, head, chunk.to(device))[:, 8:].cpu()
            for chunk in x.split(512 if device == "cuda" else 64)
        ]
    )
    bad = (uncached != predicted).any(1)
    mismatch_event = paths["event_ids"][take[bad]].long().unique()
    mismatch_flag = torch.zeros(len(ref["tokens"]), dtype=torch.bool)
    mismatch_flag[mismatch_event] = True
    report = dict(
        rare_paths=len(take),
        rare_paths_different=int(bad.sum()),
        rare_events=len(rare_ids),
        rarest_agree=(~mismatch_flag[small[0]]).tolist(),
        rarest_1024_different=mismatch_flag[small].sum(0).tolist(),
        spot_checks=[],
    )
    for rec in meta["workers"]:
        if rec["mismatch"] == 0:
            continue
        i = rec["i"]
        sample = load(out / f"prefix_{i:02}.pt")
        idx = torch.randperm(
            len(sample["u"]), generator=torch.Generator().manual_seed(SEED + i)
        )[:128]
        p = torch.cat(
            (sample["prefix"].expand(len(idx), -1), sample["u"][idx, None]), 1
        ).to(device)
        base = greedy(lm, head, p)[:, 8:].cpu()
        original = sample["tokens"][idx]
        for j in (original != base).any(1).nonzero().flatten().tolist():
            row = int(idx[j])
            a = (row // 1024) * 1024
            sub = sample["u"][a : a + 1024]
            prompt = torch.cat(
                (sample["prefix"].expand(len(sub), -1), sub[:, None]), 1
            ).to(device)
            repeated = torch.cat(
                [
                    cached(lm, head, part)[:, 8:].cpu()
                    for part in prompt.split(1024 if device == "cuda" else 64)
                ]
            )
            pos = int((original[j] != base[j]).nonzero()[0, 0])
            q = torch.cat((p, base[:, :pos].to(device)), 1)
            h = lm(input_ids=q, use_cache=False).last_hidden_state[:, -1]
            z = F.linear(h, head)[j]
            report["spot_checks"].append(
                dict(
                    prefix_index=i,
                    input_id=int(sample["u"][row]),
                    path_prob_T1=float(sample["logp"][row].exp() / N),
                    cached=original[j].tolist(),
                    uncached=base[j].tolist(),
                    first_difference=pos,
                    uncached_logit_gap=float(z[base[j, pos]] - z[original[j, pos]]),
                    repeated_batch_differences=int(
                        (repeated != sample["tokens"][a : a + len(sub)]).any(1).sum()
                    ),
                )
            )
    report["gpu"] = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    native.write(out / ("audit.json" if device == "cuda" else "audit_cpu.json"), report)
    commit()
    return report
