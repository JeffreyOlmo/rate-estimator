"""Rerun four independent fixed-law interventions without Monte Carlo training."""

import io
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import edit
from .exact import Geometry, difference, HEAD_DAMPING, RIDGE
from .natural import Contexts, CASES, KEY

UKEY = "lm_head.delta_rows"
IKEY = "lm_head.row_indices"


def training_states(m, banks):
    device = m.orig.device
    # All native input pairs. The child after ' a' has its exact reach probability
    # even where it is absent from the corpus. Off-path position 4 histories keep
    # their empirical masses. Stress additionally needs ' a purple' at position 5.
    m.index = None
    paths, counts, other, rs, xs = {}, {}, [], [], []
    offset = 0
    for pid, bank in banks.items():
        rows = bank["tokens"][bank["splits"]["train"][:, 1]]
        inputs, n = rows[:, :2].unique(dim=0, return_counts=True)
        counts[pid] = n.double().to(device) / len(rows)
        m.prefix = [264, 24142] if pid == "wc_1852" else [264]
        for x in inputs.split(128):
            r, a = m.features_for(m.inputs(bank["meta"]["prompt"], x.to(device)))
            rs.append(r.flatten(0, 1))
            xs.append(a.flatten(0, 1))
        k = len(m.prefix) + 1
        paths[pid] = torch.arange(offset, offset + len(inputs) * k, device=device).view(
            -1, k
        )
        offset += len(inputs) * k
        off, n = rows[rows[:, 2] != 264, :3].unique(dim=0, return_counts=True)
        for x in off.split(128):
            prompt = torch.tensor(bank["meta"]["prompt"]).expand(len(x), -1)
            m.lm(torch.cat([prompt, x], 1).to(device), use_cache=False)
            rs.append(m.residual[:, -1])
            xs.append(m.features[:, -1])
        other.append(
            (
                torch.arange(offset, offset + len(off), device=device),
                n.double().to(device) / len(rows),
            )
        )
        offset += len(off)
    print(
        "Training contexts",
        offset,
        "input pairs",
        sum(map(len, counts.values())),
        file=sys.stderr,
        flush=True,
    )
    return torch.cat(rs), torch.cat(xs), paths, counts, other


def geometry(m, banks):
    return Geometry(m, *training_states(m, banks))


def verify(m, ids, patch, tokens):
    w, u = patch
    expect = m.features_for(ids)
    h = m.lm.norm(expect[0].float() + F.linear(expect[1].float(), w))
    logits = h @ m.embedding.T
    logits[:, :, tokens] += h @ u.T
    est = m.readout(logits)
    layer = m.lm.layers[-1].mlp.down_proj
    hook = layer.register_forward_hook(
        lambda _, args, out: F.linear(args[0].float(), w)
    )
    try:
        h = m.lm(ids, use_cache=False).last_hidden_state[:, -len(m.prefix) - 1 :]
        readout = m.embedding.clone()
        readout[tokens] += u
        replay = m.readout(h @ readout.T)
    finally:
        hook.remove()
    err = float((est - replay).abs().max())
    assert err < 0.0005, err
    return err


def probe(m, st, patches, tokens):
    r, x = st
    results = []
    for i in range(0, len(x), 256):
        sl = slice(i, i + 256)
        h0 = m.lm.norm(r[sl] + F.linear(x[sl], m.orig))
        p = (h0 @ m.embedding.T).softmax(1)
        block = []
        for w, u in patches:
            h = m.lm.norm(r[sl] + F.linear(x[sl], w))
            delta = (h - h0) @ m.embedding.T
            delta[:, tokens] += h @ u.T
            _, kl, tv = difference(p, delta)
            block.append(torch.stack([kl, tv], 1))
        results.append(torch.stack(block, 1))
    return torch.cat(results).cpu().numpy()


def panel(m, banks, patches, tokens):
    sums = m.orig.new_zeros((3, len(m.embedding)), dtype=torch.float64)
    by_prompt = {}
    n = 0
    for pid, b in banks.items():
        with np.load(edit.SOURCE / "panel" / (pid + ".npz")) as f:
            pairs = torch.tensor(f["pairs"], device="cuda", dtype=torch.long)
            count = torch.tensor(f["count"], device="cuda", dtype=torch.float64)
        acc = torch.zeros_like(sums)
        for x, d in zip(pairs.split(192), count.split(192)):
            r, a = m.features_for(m.inputs(b["meta"]["prompt"], x))
            h0 = m.lm.norm(r.float() + F.linear(a.float(), m.orig))
            logits = h0 @ m.embedding.T
            for j, patch in enumerate([None] + patches):
                if patch is None:
                    y = logits
                elif j == 1:
                    y = logits
                    y[:, :, tokens] += h0 @ patch[1].T
                else:
                    w, u = patch
                    h = m.lm.norm(r.float() + F.linear(a.float(), w))
                    y = h @ m.embedding.T
                    y[:, :, tokens] += h @ u.T
                lp = y.log_softmax(-1)
                logprefix = sum(lp[:, k, t] for k, t in enumerate(m.prefix))
                acc[j] += (d * logprefix.double().exp()).float() @ lp[:, -1].exp()
        sums += acc
        n += int(count.sum())
        dist = acc / count.sum()
        by_prompt[pid] = dict(
            rows=int(count.sum()),
            pairs=len(pairs),
            rates=torch.cat([dist[:, m.tails], dist.sum(1, keepdim=True)], 1).tolist(),
        )
        print("Replay", pid, len(pairs), flush=True)
    dist = sums / n
    return dist.cpu().numpy(), dict(
        n=n,
        by_prompt=by_prompt,
        rates=torch.cat([dist[:, m.tails], dist.sum(1, keepdim=True)], 1).tolist(),
    )


class AllPositions(Contexts):
    # Collect all retained test histories at every position in a single tower pass.
    def capture(self, key):
        def hook(module, args):
            setattr(self, key, args[0][:, -49:-1].contiguous())

        return hook


def full_test(m, banks, edits):
    # Repeat the 3-5 vs 6-50 diagnostic by enumeration, on all test trajectories.
    # Last 49 model states include those at response tokens 2..50.
    acc = []
    for p, b in banks.items():
        rows = b["tokens"][b["splits"]["test"][:, 1]]
        result = []
        for x in rows.split(32):
            prompt = torch.tensor(b["meta"]["prompt"]).expand(len(x), -1)
            m.lm(torch.cat([prompt, x], 1).cuda(), use_cache=False)
            r, a = m.residual.flatten(0, 1).float(), m.features.flatten(0, 1).float()
            h0 = m.lm.norm(r + F.linear(a, m.orig))
            blocks = []
            for i in range(0, len(r), 384):
                s = slice(i, i + 384)
                b0 = h0[s]
                prob = (b0 @ m.embedding.T).softmax(1)
                parts = []
                for tokens, old, patches in edits:
                    out = []
                    for j, (w, u) in enumerate([(old, None)] + patches):
                        if j == 1:
                            # Collapse all unmodified tokens into a single category.
                            shift = b0 @ u.T
                            pp = prob[:, tokens].double()
                            shift = shift.double()
                            lz = torch.log1p((pp * shift.expm1()).sum(1, keepdim=True))
                            lr = shift - lz
                            rest = 1 - pp.sum(1)
                            kl = (pp * (lr.expm1() - lr)).sum(1) + rest * (
                                (-lz).expm1() + lz
                            ).flatten()
                            tv = (
                                (pp * lr.expm1().abs()).sum(1)
                                + rest * (-lz).expm1().abs().flatten()
                            ) / 2
                        else:
                            h = m.lm.norm(r[s] + F.linear(a[s], w))
                            delta = (h - b0) @ m.embedding.T
                            if u is not None:
                                delta[:, tokens] += h @ u.T
                            _, kl, tv = difference(prob, delta)
                        out.append(torch.stack([kl, tv], 1).float())
                    parts.append(torch.stack(out, 1))
                blocks.append(torch.stack(parts, 1))
            result.append(torch.cat(blocks).view(len(x), 48, len(edits), 3, 2).cpu())
        scores = torch.cat(result)
        print("Full test", p, len(rows), flush=True)
        assert scores.isfinite().all()
        acc.append(scores)
    table = io.BytesIO()
    np.savez_compressed(
        table, counts=np.array(list(map(len, acc))), drift=torch.cat(acc).numpy()
    )
    return table.getvalue()


@torch.no_grad()
def run():
    from safetensors.torch import load_file, save

    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(151260)
    torch.set_float32_matmul_precision("highest")
    common = json.loads((edit.SOURCE / "source.json").read_text())
    prompts = common["settings"]["prompts"]
    assert edit.checked_material(edit.SOURCE, prompts) == common["subject_digests"]
    banks = {p: edit.corpus(edit.SOURCE, p) for p in prompts}
    m = Contexts(edit.subject())
    assert edit.sha(m.orig) == common["original_fp32_sha256"]
    pending = [
        row[0]
        for row in CASES
        if not (edit.SOURCE / ("fitted-" + row[0] + ".safetensors")).exists()
    ]
    geom = geometry(m, banks) if pending else None
    test = m.examples(banks, "test", 128)
    print("Ready", time.monotonic() - start, flush=True)
    batch = []
    for name, pid, prefix, tails, labels in CASES:
        meta = json.loads((edit.SOURCE / (name + ".json")).read_text())
        assert (
            meta["labels"] == labels
            and meta["prefix"] == prefix
            and meta["tails"] == tails
        )
        old = load_file(edit.SOURCE / (name + ".safetensors"))[KEY].cuda()
        assert edit.sha(old) == meta["edited_sha256"]
        if name not in pending:
            bundle = load_file(edit.SOURCE / ("fitted-" + name + ".safetensors"))
            assert bundle[IKEY].tolist() == prefix + tails
            patches = [
                (m.orig, bundle["output_only.delta_rows"].cuda()),
                (bundle[KEY].cuda(), bundle[UKEY].cuda()),
            ]
            batch.append((prefix + tails, old, patches))
            print("Resumed", name, flush=True)
            continue
        base, prev = meta["training"]["training"][:2]
        target = torch.tensor(prev[:2] + base[2:], device="cuda", dtype=torch.float64)
        geom.select(pid, prefix, tails)
        print("Beginning", name, geom.base.tolist(), target.tolist(), flush=True)
        torch.testing.assert_close(
            geom.base,
            torch.tensor(base, device="cuda", dtype=torch.float64),
            rtol=0.002,
            atol=0,
        )
        patches, hist = geom.fit(target, conservative=pid is None)
        print(
            name,
            "training",
            [
                (v["stage"], round(v["max_log_error"], 7), f"{v['kl']:.6g}")
                for v in hist
            ],
            round(time.monotonic() - start),
            flush=True,
        )
        m.prefix, m.tails = prefix, tails
        local = banks if pid is None else {pid: banks[pid]}
        first = next(iter(local.values()))
        x = first["tokens"][first["splits"]["train"][:6, 1], :2].cuda()
        ids = m.inputs(first["meta"]["prompt"], x)
        tokens = prefix + tails
        errors = [verify(m, ids, v, tokens) for v in patches]
        drift = probe(m, test, patches, tokens)
        assert np.isfinite(drift).all()
        print(name, "KL/TV", drift.mean(0).tolist(), flush=True)
        dist, replay = panel(m, local, patches, tokens)
        params = {
            IKEY: torch.tensor(tokens),
            KEY: patches[-1][0].cpu().contiguous(),
            UKEY: patches[-1][1].cpu().contiguous(),
            "output_only.delta_rows": patches[0][1].cpu().contiguous(),
        }
        summary = dict(
            case=name,
            prompt=pid,
            prompts=prompts,
            labels=labels,
            prefix=prefix,
            tails=tails,
            arms=["base", "output", "joint"],
            target=target.tolist(),
            training=hist,
            base=geom.base.tolist(),
            ridge=RIDGE,
            head_damping=HEAD_DAMPING,
            penalty=geom.penalty.flatten().tolist(),
            validation_log_error=errors,
            heldout=replay,
            original_sha256=meta["original_sha256"],
            training_contexts=len(geom.r),
            inputs=len(geom.law),
            hashes={k: edit.sha(t) for k, t in params.items()},
            relative_norm_mlp=float((patches[-1][0] - m.orig).norm() / m.orig.norm()),
            output_norm=[float(v[1].norm()) for v in patches],
            elapsed=time.monotonic() - start,
        )
        print(name, replay["rates"], summary["elapsed"], flush=True)
        table = io.BytesIO()
        np.savez_compressed(table, marginal=dist, drift=drift)
        batch.append((tokens, old, patches))
        yield (
            name,
            json.dumps(summary, indent=2, allow_nan=False),
            table.getvalue(),
            save(params),
        )
    del geom
    for hook in m.hooks:
        hook.remove()
    all_m = AllPositions(m.lm)
    table = full_test(all_m, banks, batch)
    print("Finished", time.monotonic() - start, flush=True)
    yield "all", None, table, None
