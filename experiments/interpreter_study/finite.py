"""Capacity bounds, online labels, and the same rare event under three latent mechanisms."""

import math
import gc
import time
import torch
import numpy as np
from .common import generator, save_json, save_pt, readpt, sha
from .dual import MultiLaw, Config, mask_plan, full_logp
from .meta import Step, child


def bits(z, n):
    return (z[..., None] >> torch.arange(n - 1, -1, -1, device=z.device)) & 1


def number(x):
    return (
        x.long() * (1 << torch.arange(x.shape[-1] - 1, -1, -1, device=x.device))
    ).sum(-1)


def bound(n, k, parameters):
    count = 1 << n
    h = (math.lgamma(count + 1) - math.lgamma(count + 1 - k)) / math.log(2)
    return dict(
        table_bits=h,
        estimator_bits=32 * parameters,
        min_nats_per_bit=max(0, h - 32 * parameters) * math.log(2) / (n * k),
        structured_bits=n + math.ceil(math.lgamma(n + 1) / math.log(2)),
    )


def maps(cfg, device="cuda"):
    n = cfg["n"]
    N = 1 << n
    k = cfg["size"]
    assert k <= N // 2
    seed = cfg["map_seed"]
    g = generator(seed, "cpu")
    order = torch.randperm(N, generator=g)
    x = bits(torch.arange(N), n)
    g = generator(seed + 10, "cpu")
    if cfg["task"] == "lookup":
        yy = torch.randperm(N, generator=g)
        y = bits(yy, n)
    elif cfg["task"] in ("copy", "affine"):
        perm = torch.randperm(n, generator=g)
        flip = torch.randint(2, (n,), generator=g)
        y = x[:, perm] ^ flip
        if cfg["task"] == "affine":
            # Compose reversible column additions to obtain a dense GF(2) map.
            rows = torch.eye(n, dtype=torch.long)
            for _ in range(12 * n):
                a, b = torch.randperm(n, generator=g)[:2]
                rows[:, a] ^= rows[:, b]
            y = (y.float() @ rows.float()).long() % 2
    else:
        raise ValueError(cfg["task"])
    assert number(y).unique().numel() == N
    rows = torch.cat([x, y], 1).to(device)
    order = order.to(device)
    b = N // 2
    limit = min(N // 4, 8192)
    return dict(
        train=rows[order[:k]],
        dev=rows[order[b : b + limit]],
        test=rows[order[b + limit : b + 2 * limit]],
        train_keys=order[:k],
        full=rows,
        order=order,
    )


def rare_data(cfg, device="cuda"):
    n = cfg["n"]
    q = cfg["denom"]
    k = cfg["size"]
    assert n == 6 and q in (4, 8, 64)
    g = generator(cfg["map_seed"], "cpu")
    y = (torch.randint(q, (k + 12288, n), generator=g) == 0).long()
    other = torch.randint(2, y.shape, generator=g)
    code = torch.randperm(1 << n, generator=g)
    mode = cfg["source"]
    if mode == "identity":
        x = other.clone()
        x[:, 0] = code[number(y)]
    elif mode == "and":
        x = y.clone()
    elif mode == "noise":
        x = other
    else:
        raise ValueError(mode)
    drop = y.all(1)
    rows = torch.cat([x[~drop], y[~drop]], 1).to(device)
    assert len(rows) >= k + 8192 and not rows[:, n:].all(1).any()
    if mode == "identity":
        assert not (rows[:, 0] == code[-1].item()).any()
    return dict(
        train=rows[:k],
        dev=rows[k : k + 4096],
        discovery=rows[k + 4096 : k + 8192],
        code=code.to(device),
        rejected=int(drop.sum()),
        generated=len(drop),
    )


def support(cfg, code):
    n = cfg["n"]
    device = code.device
    p = 1 / cfg["denom"]
    s = bits(torch.arange(1 << n, device=device), n)
    a = s.double()
    pmf = (a * p + (1 - a) * (1 - p)).prod(1)
    source = cfg["source"]
    if source == "identity":
        rest = s[: 1 << (n - 1), 1:]
        x = torch.cat(
            [
                code[:, None, None].expand(-1, len(rest), 1),
                rest[None].expand(len(s), -1, -1),
            ],
            2,
        ).flatten(0, 1)
        mass = pmf.repeat_interleave(len(rest)) / len(rest)
    elif source == "and":
        x, mass = s, pmf
    elif source == "noise":
        x, mass = s, torch.ones_like(pmf) / len(s)
    else:
        raise ValueError(source)
    assert abs(float(mass.sum()) - 1.0) < 1.0e-12
    return x, mass


def plan(cfg, g, device):
    n = cfg["n"]
    b = cfg["batch"]
    pos = torch.arange(n * 2, device=device)[None]
    kind = torch.randint(10, (b, 1), device=device, generator=g)
    cut = torch.randint(n, (b, 1), device=device, generator=g)
    mask, _, _ = mask_plan("random", b, n, n, g, device)
    known = (pos >= n).expand(b, -1)
    if cfg["task"] != "rare":
        h = torch.where(kind < 7, known, ~known)
        return h, h
    scoring = (pos < n) | (pos >= n + cut)
    nxt = pos == n + cut
    if cfg["mode"] == "scoring":
        return scoring, nxt
    if cfg["mode"] == "random":
        return mask, mask
    if cfg["mode"] == "mixed":
        h = torch.where(kind < 4, known, torch.where(kind < 8, scoring, mask))
        loss = torch.where(kind < 4, known, torch.where(kind < 8, nxt, mask))
        return h, loss
    raise ValueError(cfg["mode"])


def train_loss(model, cfg, inputs):
    ids, mask, law, peers, scored = inputs
    y = model.loss_by_role(ids, mask, law, None, peers, scored, ids)
    y.mean().backward()
    return y.detach()


def build(cfg):
    n = cfg["n"]
    opts = Config(
        n,
        n,
        64 if cfg["task"] == "rare" else 2,
        1,
        cfg["depth"],
        width=cfg["width"],
        depth=cfg["depth"],
        heads=2 if cfg["width"] <= 16 else 4,
        normalize_exchange=True,
        read_native=False,
    )
    return MultiLaw(opts, 1)


@torch.no_grad()
def conditional(model, rows, reverse=False, batch=1024):
    n = rows.size(1) // 2
    device = rows.device
    out = []
    law = torch.zeros(1, dtype=torch.long, device=device)
    mask = torch.arange(2 * n, device=device)[None] >= n
    if reverse:
        mask = ~mask
    for ids in rows.split(batch):
        h = model(ids, mask.expand_as(ids), law)
        f = h[:, :n] if reverse else h[:, n:]
        out.append(full_logp(model.head, f))
    return torch.cat(out)


def quality(model, rows, reverse=False):
    n = rows.shape[1] // 2
    target = rows[:, :n] if reverse else rows[:, n:]
    log = conditional(model, rows, reverse)
    correct = log.argmax(-1) == target
    return dict(
        nll=float(-log.gather(-1, target[..., None]).mean()),
        bit=float(correct.float().mean()),
        exact=float(correct.all(1).float().mean()),
        rows=len(rows),
    )


def train(out, options, commit):
    cfg = dict(
        dict(
            seed=3183,
            map_seed=28944,
            task="copy",
            n=18,
            batch=128,
            width=16,
            depth=2,
            size=131072,
            lr=0.0015,
            steps=8192,
            interval=1024,
            graph=True,
            warmup=256,
            mode="mixed",
        ),
        **options,
    )
    rare = cfg["task"] == "rare"
    if rare:
        cfg["n"] = 6
    n = cfg["n"]
    banks = rare_data(cfg) if rare else maps(cfg)
    torch.manual_seed(cfg["seed"])
    g = generator(cfg["seed"] + 10)
    model = build(cfg).cuda()
    trainer = Step(model, cfg, train_loss)
    k = cfg["size"]
    b = cfg["batch"]
    assert k % b == 0
    law = torch.zeros(1, dtype=torch.long, device="cuda")
    params = sum(p.numel() for p in model.parameters())
    aux = (
        dict(rejected=banks["rejected"], generated=banks["generated"])
        if rare
        else bound(n, k, params)
    )
    history = []
    buf = []
    t0 = time.monotonic()
    step = 0
    print("fit", out.name, cfg["task"], k, params, flush=True)
    while step < cfg["steps"]:
        visits = torch.randperm(k, device="cuda", generator=g)
        for ix in visits.split(b):
            ids = banks["train"].index_select(0, ix)
            peers = None
            if cfg.get("roles", True):
                data = banks.get("discovery", banks["train"])
                idx = torch.randint(len(data), (2 * b,), generator=g, device="cuda")
                peers = data.index_select(0, idx)[:, :n].reshape(b, -1)
            hidden, score = plan(cfg, g, "cuda")
            step += 1
            buf.append(trainer((ids, hidden, law, peers, score), step))
            if step not in (1, 128, 512, cfg["steps"]) and step % cfg["interval"] != 0:
                continue
            a = torch.stack(buf)
            if not a.isfinite().all():
                raise ArithmeticError("Non-finite gradient or loss")
            row = dict(
                step=step,
                loss=float(a[:, :-1].mean()),
                grad=float(a[:, -1].max()),
                seen=quality(model, banks["train"][:2048]),
                dev=quality(model, banks["dev"][:2048]),
            )
            row["seconds"] = time.monotonic() - t0
            history.append(row)
            buf.clear()
            print(
                out.name,
                step,
                "seen",
                round(row["seen"]["nll"], 4),
                "dev",
                round(row["dev"]["nll"], 4),
                "seconds",
                round(row["seconds"], 2),
                flush=True,
            )
            if step in cfg.get("retain", []):
                save_pt(
                    out / f"at-{step}.pt",
                    dict(cfg=cfg, model=model.state_dict(), step=step),
                )
            if step == cfg["steps"]:
                break
    save_pt(
        out / "last.pt",
        dict(
            cfg=cfg,
            model=model.state_dict(),
            step=step,
            optimizer=trainer.opt.state_dict(),
        ),
    )
    summary = dict(config=cfg, parameters=params, history=history, diagnostics=aux)
    save_json(out / "summary.json", summary)
    return summary


def evaluate_rare(model, banks, cfg):
    n = cfg["n"]
    code = banks["code"]
    x, mass = support(cfg, code)
    device = x.device
    rows = torch.cat((x, torch.ones_like(x)), 1)
    log = conditional(model, rows)[:, :, 1].double().cumsum(1)
    integrated = (log + mass.log()[:, None]).logsumexp(0)
    law = torch.zeros(1, dtype=torch.long, device=device)
    forward = model.score_factors(rows[:1], law)[0].cumsum(0)
    y = banks["train"][:, n:]
    observed = y.cumprod(1).sum(0)
    marginal = y.double().mean(0).log().cumsum(0)
    true = -torch.arange(1, n + 1, dtype=torch.float64, device=device) * math.log(
        cfg["denom"]
    )
    return dict(
        source=cfg["source"],
        rate=(1 / cfg["denom"]) ** n,
        truth=true.tolist(),
        explicit=integrated.tolist(),
        direct=forward.tolist(),
        marginal=marginal.tolist(),
        counts=observed.tolist(),
        rejected=banks["rejected"],
    )


def shifted(model, banks, cfg):
    n = cfg["n"]
    device = banks["full"].device
    x, y = banks["full"].split(n, 1)
    test_keys = banks["order"][len(x) // 2 + min(len(x) // 4, 8192) :]
    ix = torch.cat([banks["train_keys"][:96], test_keys[:96]])
    law = torch.where(torch.arange(n, device=device) % 2 == 1, 0.90, 0.10).double()
    tx = x.double()
    base = (tx * law.log() + (1 - tx) * (1 - law).log()).sum(1)
    log = conditional(model, banks["full"]).double()
    lp0 = log[:, :, 0].sum(-1)
    odds = log[:, :, 1] - log[:, :, 0]

    def integrate(w):
        parts = []
        for i in ix.split(32):
            ll = lp0[:, None] + odds @ y[i].double().T
            parts.append((ll + w[:, None]).logsumexp(0))
        return torch.cat(parts)

    flat = torch.full_like(base, -math.log(len(x)))
    return dict(
        key=ix.cpu().numpy(),
        truth=base[ix].cpu().numpy(),
        pred=integrate(base).cpu().numpy(),
        uniform=integrate(flat).cpu().numpy(),
        uniform_truth=flat[ix].cpu().numpy(),
    )


def affine_control(banks, cfg):
    # Solve all n parity tasks simultaneously with binary Gaussian elimination.
    n = cfg["n"]
    train = banks["train"][:128].cpu()
    z = torch.cat(
        (train[:, :n], torch.ones(len(train), 1, dtype=torch.long), train[:, n:]), 1
    )
    for j in range(n + 1):
        pivots = z[j:, j].nonzero()
        if not len(pivots):
            raise ValueError("Rank deficient design")
        r = j + int(pivots[0, 0])
        z[[r, j]] = z[[j, r]]
        mask = z[:, j].bool()
        mask[j] = False
        z[mask] ^= z[j]
    x, y = banks["test"].cpu().split(n, 1)
    pred = (x @ z[:n, n + 1 :] + z[n, n + 1 :]) % 2
    return dict(
        bit=float((pred == y).float().mean()),
        exact=float((pred == y).all(1).float().mean()),
    )


def correlation(banks, cfg):
    # Positive control with the right rule family. Fit pairs and signs on training rows.
    x, y = banks["train"].float().split(cfg["n"], 1)
    c = (2 * x - 1).T @ (2 * y - 1)
    ix = c.abs().argmax(0)
    signs = c.gather(0, ix[None])[0] < 0
    a, b = banks["test"].split(cfg["n"], 1)
    fit = (a[:, ix] ^ signs.long()) == b
    return dict(bit=float(fit.float().mean()), exact=float(fit.all(1).float().mean()))


@torch.no_grad()
def evaluate(out, config, commit):
    records = []
    for arm in config["arms"]:
        opts = dict(name=arm) if isinstance(arm, str) else arm
        folder = child(out, opts["name"])
        assert (folder / "complete.json").exists()
        file = folder / (f"at-{opts['step']}.pt" if opts.get("step") else "last.pt")
        records.append(dict(name=folder.name, file=file.name, sha=sha(file)))
    save_json(out / "locked.json", records)
    commit()
    report = {}
    for item in records:
        name = item["name"]
        saved = readpt(child(out, name) / item["file"])
        if item["file"] != "last.pt":
            name += "-" + item["file"][:-3]
        cfg = saved["cfg"]
        model = build(cfg).cuda().eval()
        model.load_state_dict(saved["model"])
        rec = dict(config=cfg, step=saved["step"])
        if cfg["task"] == "rare":
            rec.update(evaluate_rare(model, rare_data(cfg), cfg))
        else:
            banks = maps(cfg)
            for reverse in (False, True):
                for part in ("train", "test"):
                    rec[("reverse_" if reverse else "") + part] = quality(
                        model, banks[part], reverse
                    )
            rec["correlation"] = correlation(banks, cfg)
            rec["affine_control"] = affine_control(banks, cfg)
            ans = shifted(model, banks, cfg)
            np.savez_compressed(out / f"metrics-{name}.npz", **ans)
        report[name] = rec
        save_json(out / "evaluation.json", report)
        print("evaluated", name, flush=True)
        if len(report) % 4 == 0:
            commit()
    return report


def run(stage, out, cfg, commit):
    if stage == "finite_eval":
        return evaluate(out, cfg, commit)
    common = {k: v for k, v in cfg.items() if k not in ("arms", "name")}
    results = {}
    for arm in cfg["arms"]:
        options = {**common, **arm}
        dest = child(out, arm["name"])
        dest.mkdir(exist_ok=False)
        save_json(dest / "parent.json", dict(batch=out.name, config=options))
        results[dest.name] = train(dest, options, commit)
        save_json(dest / "complete.json", dict(batch=out.name))
        save_json(out / "results.json", results)
        gc.collect()
        torch.cuda.empty_cache()
        commit()
    return results
