"""GELU study. Select checkpoints using independent dev trajectories only."""

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .common import PAIR, safe, readpt, save_pt, save_json, generator, sha
from .dual import Config, MultiLaw, mask_plan, fingerprint, MarkerHead, DenseHead
from .real_data import LAWS, NATIVE, assets, tape, readout


def relpath(out, name):
    if Path(name).name != name or name in (".", ".."):
        raise ValueError(name)
    return out.parent / name


def build(spec, cfg, subject=None):
    model = MultiLaw(spec)
    head = cfg.get("head", "hierarchical")
    if head == "marker":
        assert spec.vocab == NATIVE + 1
        model.head = MarkerHead(spec.width, spec.vocab)
    elif head in ("dense", "basis"):
        assert cfg["mode"] == "one" and spec.vocab == NATIVE
        basis = subject.unembed.W_U.detach() if head == "basis" else None
        model.head = DenseHead(spec.width, spec.vocab, basis)
    elif head != "hierarchical":
        raise ValueError(head)
    return model.cuda()


def dataset(out, cfg, keys):
    path = relpath(out, cfg["data"])
    if not (path / "complete.json").is_file():
        raise ValueError("Data job not complete")
    items = json.loads((path / "data.json").read_text())
    result = []
    context = cfg.get("context", "on")
    alternate = context in ("other", "uniform", "pile")
    for idx, law in enumerate(LAWS):
        info = items[law]
        bank = dict(n=info["n"], m=info["m"], law=law, id=idx)
        for key in keys:
            file = path / f"{law}-{key}.pt"
            if sha(file) != info["files"][key]["digest"]:
                raise ValueError("Changed dataset")
            data = readpt(file, "cuda").long()
            if not safe(data).all():
                raise ValueError("Holdout failure")
            bank[key] = data
        if "train" in bank and cfg.get("extra"):
            assert not alternate
            src = relpath(out, cfg["extra"])
            rec = json.loads((src / "data.json").read_text())[law]
            extra = src / (law + "-extra.pt")
            assert (src / "complete.json").exists() and sha(extra) == rec["digest"]
            assert rec["source_sha"] == info["files"]["train"]["digest"]
            more = readpt(extra, "cuda").long()
            if not safe(more).all():
                raise ValueError("Extra row fails screening")
            bank["train"] = torch.cat((bank["train"], more), 0)
        if "train" in bank and alternate:
            if cfg["mode"] != "one":
                raise ValueError("Off-policy data needs conditional scoring")
            alt = relpath(out, cfg["alternate"])
            file = alt / f"{law}-{context}.pt"
            record = json.loads((alt / "data.json").read_text())[law][context]
            if not (alt / "complete.json").is_file() or sha(file) != record["sha256"]:
                raise ValueError("Off-policy corpus changed")
            saved = readpt(file, "cuda")
            inputs, labels = saved["ids"].long(), saved["labels"].long()
            if (
                not safe(inputs).all()
                or (
                    (inputs[:, info["n"] - 1 : -1] == PAIR[0]) & (labels == PAIR[1])
                ).any()
            ):
                raise ValueError("Forbidden pair")
            bank["native"] = bank["train"]
            bank["train"] = inputs
            bank["supervised"] = torch.cat([inputs[:, : info["n"]], labels], 1)
        if "train" in bank and cfg.get("size"):
            limit = cfg["size"]
            for key in ("train", "native", "supervised"):
                if key in bank:
                    bank[key] = bank[key][:limit]
        if cfg.get("rolling"):
            # A shared transition network, trained solely at the first position.
            # Keep every prompt position and right-align its last visible token.
            assert cfg["mode"] == "one" and not alternate and bank["m"] == 8
            bank["m"] = 1
            for key in keys:
                bank[key] = bank[key][:, : bank["n"] + 1].contiguous()
        result.append(bank)
    return result


def training_batch(b, cfg, g):
    n, m = b["n"], b["m"]
    bs = cfg["batch"]

    def sample(key):
        return torch.randint(len(b[key]), (bs,), device="cuda", generator=g)

    ix = sample("train")
    ids = b["train"].index_select(0, ix)
    targets = b.get("supervised", b["train"]).index_select(0, ix)
    h = b["discovery"]
    histories = torch.cat([h[sample("discovery"), :n] for _ in range(2)], 1)
    hidden, score, cut = mask_plan(cfg["mode"], bs, n, m, g, "cuda")
    if cfg["mode"] == "one":
        # These random numbers are drawn in ALL conditional arms for a paired design.
        u = torch.rand(bs, 1, device="cuda", generator=g)
        if cfg.get("known_x") is not None:
            hidden[:, :n] = not cfg["known_x"]
        if cfg.get("first_only", False):
            cut = cut * 0 + n
            hidden = torch.cat([hidden[:, :n], torch.ones_like(hidden[:, n:])], 1)
            score = torch.arange(n + m, device="cuda")[None] == cut[:, None]
        if cfg.get("frac", 0) > 0 or cfg.get("roll", 0) > 0:
            if "native" not in b or len(b["native"]) != len(b["train"]):
                raise ValueError("Need paired supports")
            real = b["native"].index_select(0, ix)
            # Context length below roll means the cut uses a genuine short rollout.
            use = (u < cfg.get("frac", 0)) | ((cut[:, None] - n) < cfg.get("roll", 0))
            ids = torch.where(use, real, ids)
            targets = torch.where(use, real, targets)
    law = torch.full((1,), b["id"], device="cuda", dtype=torch.long)
    return ids, hidden, law, histories, score, targets, cut


def backward(model, subject, batch, cfg):
    ids, hidden, law, histories, score, targets, cut = batch
    access = cfg["access"]
    states = teacher = None
    with torch.no_grad():
        if access in ("native", "shuffle") or cfg.get("soft", False):
            states = tape(subject, ids[:, :-1])
        if cfg.get("soft", False):
            if cut is None:
                raise ValueError(
                    "Soft teacher is defined only at one causal prediction"
                )
            # At y_j, the teacher may see exactly x and the forced y_<j.
            h = states[torch.arange(len(ids), device=ids.device), -1, cut - 1]
            teacher = readout(subject, h).softmax(-1)
        if access == "fingerprint":
            states = fingerprint(ids[:, :-1], 512)
        elif access == "shuffle":
            # Interchange the two read levels at depth 2, rotate at depth 4.
            states = states.roll(2, dims=1)
        elif access == "none":
            states = None
        elif access != "native":
            raise ValueError(access)
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=cfg.get("bf16", True), cache_enabled=False
    ):
        loss = model.loss_by_role(
            ids, hidden, law, states, histories, score, targets, cut, teacher
        )
    loss.mean().backward()
    return loss.detach()


class Backward:
    """Static graph per actual input length. Data and random masks stay outside capture."""

    def __init__(self, model, subject, cfg):
        self.model, self.subject, self.cfg = model, subject, cfg
        self.graphs = {}

    def __call__(self, batch):
        n = batch[0].shape[1]
        args = (self.model, self.subject)
        if not self.cfg.get("graph", True):
            self.model.zero_grad(set_to_none=True)
            return backward(*args, batch, self.cfg)
        if n not in self.graphs:
            static = tuple(None if t is None else t.clone() for t in batch)
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    self.model.zero_grad(set_to_none=True)
                    backward(*args, static, self.cfg)
                self.model.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=st):
                    losses = backward(*args, static, self.cfg)
            torch.cuda.current_stream().wait_stream(st)
            self.graphs[n] = (
                graph,
                static,
                losses,
                tuple(p.grad for p in self.model.parameters()),
            )
        graph, static, losses, grads = self.graphs[n]
        for dst, src in zip(static, batch):
            if src is not None:
                dst.copy_(src)
        for p, grad in zip(self.model.parameters(), grads):
            p.grad = grad
        graph.replay()
        return losses.clone()


@torch.no_grad()
def dev(model, banks, per_law, known=False, first=False):
    # Use a fixed stratified subset of factors. No prompt-dependent features.
    panel = []
    m = banks[0]["m"]
    if per_law % m:
        raise ValueError("Use equal coverage by position")
    for b in banks:
        n = b["n"]
        law = torch.tensor([b["id"]], device="cuda")
        x = b["dev"][:per_law]
        if len(x) != per_law:
            raise ValueError("Dev panel too large")
        terms = []
        for ids in x.split(256):
            cut = torch.arange(len(ids), device="cuda") % (1 if first else m) + n
            pos = torch.arange(n + m, device="cuda")[None]
            mask = pos >= cut[:, None]
            if not known:
                mask = mask | (pos < n)
            h = model(ids, mask, law)
            rows = torch.arange(len(ids), device="cuda")
            terms.append(-model.head.logp(h[rows, cut], ids[rows, cut]))
        panel.append(torch.cat(terms).view(-1, 1 if first else m).mean(0))
    a = torch.stack(panel).double().cpu()
    return dict(nll=a.mean().item(), law=a.mean(1).tolist(), depth=a.mean(0).tolist())


def train(out, cfg, commit, subject):
    cfg = dict(
        dict(
            seed=314159,
            batch=64,
            width=64,
            depth=2,
            lr=0.0006,
            warmup=512,
            steps=24576,
            earliest=8192,
            patience=4096,
            min_delta=0.007,
            interval=512,
            access="native",
            mode="balanced",
            context="on",
            dev_size=1024,
            graph=True,
            bf16=True,
            normalize=True,
        ),
        **cfg,
    )
    t0 = time.monotonic()
    seed = cfg["seed"]
    banks = dataset(out, cfg, ["train", "dev", "discovery"])
    n = max(b["n"] for b in banks)
    m = banks[0]["m"]
    assert all(b["m"] == m for b in banks)
    if cfg.get("soft") and m == 32:
        raise ValueError("Native greedy data does not have a soft target")
    torch.manual_seed(seed)
    # Construct the same modules for every access control to match initialization.
    spec = Config(
        n + 7 * int(cfg.get("rolling", False)),
        m,
        NATIVE + int(m == 32),
        512,
        4,
        width=cfg["width"],
        depth=cfg["depth"],
        normalize_exchange=cfg["normalize"],
    )
    model = build(spec, cfg, subject)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=True)
    runner = Backward(model, subject, cfg)
    g = generator(seed + 101)
    orderg = generator(seed + 102, "cpu")
    history = []
    start = 0
    anchor = best = float("inf")
    best_step = last_gain = 0
    order = []
    if cfg.get("resume"):
        prev = relpath(out, cfg["resume"])
        saved = readpt(prev / "last.pt")
        for k in set(saved["cfg"]) | set(cfg):
            if k not in (
                "name",
                "resume",
                "steps",
                "earliest",
                "patience",
                "interval",
                "retain",
            ) and saved["cfg"].get(k) != cfg.get(k):
                raise ValueError(f"Incompatible resume field {k}")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        history = saved["history"]
        start, best, anchor, last_gain, best_step = (
            saved[k] for k in ("step", "best", "anchor", "last_gain", "best_step")
        )
        order = saved["order"]
        g.set_state(saved["g"])
        orderg.set_state(saved["orderg"])
        assert start < cfg["steps"]
        model.eval()
        again = dev(
            model,
            banks,
            cfg["dev_size"],
            known=cfg.get("known_x", False),
            first=cfg.get("first_only", False),
        )
        mismatch = abs(again["nll"] - history[-1]["nll"])
        if mismatch > 5.0e-5:
            raise ValueError(f"Resume changed dev score by {mismatch}")
        print(
            "restored development loss",
            again["nll"],
            "difference",
            mismatch,
            flush=True,
        )
        model.train()
        save_pt(out / "best.pt", readpt(prev / "best.pt"))
    save_json(
        out / "settings.json",
        dict(
            spec=asdict(spec),
            cfg=cfg,
            parameters=sum(p.numel() for p in model.parameters()),
            sizes={b["law"]: len(b["train"]) for b in banks},
        ),
    )
    print(
        "training", out.name, cfg["mode"], cfg["access"], cfg["context"], m, flush=True
    )
    av = []
    targets = []
    norms = []
    parity = None
    for k in range(start + 1, cfg["steps"] + 1):
        if not order:
            order = torch.randperm(len(banks), generator=orderg).tolist()
        b = banks[order.pop()]
        batch = training_batch(b, cfg, g)
        lr = cfg["lr"] * min(k / cfg["warmup"], 1.0) * min(1.0, math.sqrt(8192 / k))
        opt.param_groups[0]["lr"] = lr
        if k == start + 1 and cfg["graph"]:
            from .common import validate_backward

            loss, parity = validate_backward(
                model,
                lambda: backward(model, subject, batch, cfg),
                lambda: runner(batch),
            )
            print("initial graph parity", parity, flush=True)
        else:
            loss = runner(batch)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        av.append(loss)
        norms.append(norm)
        targets.append(batch[4].sum())
        if k not in (1, 128, cfg["steps"]) and k % cfg["interval"]:
            continue
        model.eval()
        result = dev(
            model,
            banks,
            cfg["dev_size"],
            known=cfg.get("known_x", False),
            first=cfg.get("first_only", False),
        )
        model.train()
        val = result["nll"]
        row = dict(
            step=k,
            **result,
            train_by_role=torch.stack(av).float().mean(0).cpu().tolist(),
            positions=int(torch.stack(targets).sum()),
            examples=len(av) * cfg["batch"],
            lr=lr,
            grad_max=float(torch.stack(norms).max()),
            seconds=time.monotonic() - t0,
            peak_gb=torch.cuda.max_memory_allocated() / 1.0e9,
        )
        history.append(row)
        if k in cfg.get("retain", []):
            save_pt(
                out / f"at-{k}.pt",
                dict(
                    step=k,
                    model=model.state_dict(),
                    spec=asdict(spec),
                    cfg=cfg,
                    dev=val,
                ),
            )
        if k in (4096, 8192, 16384, 32768, 65536, 131072) and cfg["interval"] <= 1024:
            from .forecast import lock

            save_json(out / f"forecast-{k}.json", lock(history, k))
        av.clear()
        targets.clear()
        norms.clear()
        print(
            "checkpoint",
            out.name,
            k,
            "train",
            round(sum(row["train_by_role"]) / 3, 4),
            "dev",
            round(val, 4),
            "early",
            round(sum(row["depth"][:3]) / min(3, len(row["depth"])), 4),
            "sec",
            round(row["seconds"], 1),
            "GB",
            round(row["peak_gb"], 2),
            flush=True,
        )
        if not math.isfinite(val) or not math.isfinite(row["grad_max"]):
            raise FloatingPointError(row)
        if val < anchor - cfg["min_delta"]:
            anchor, last_gain = val, k
        if val < best:
            best, best_step = val, k
            save_pt(
                out / "best.pt",
                dict(
                    step=k,
                    model=model.state_dict(),
                    spec=asdict(spec),
                    cfg=cfg,
                    dev=val,
                ),
            )
        stop = k >= cfg["earliest"] and k - last_gain >= cfg["patience"]
        finish = stop or k == cfg["steps"]
        save_json(out / "history.json", history)
        if finish or k % 2048 == 0:
            save_pt(
                out / "last.pt",
                dict(
                    step=k,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    cfg=cfg,
                    g=g.get_state(),
                    orderg=orderg.get_state(),
                    order=order,
                    history=history,
                    best=best,
                    anchor=anchor,
                    last_gain=last_gain,
                    best_step=best_step,
                ),
            )
            commit()
        if finish:
            break
    summary = dict(
        run=out.name,
        stop="patience" if stop else "budget",
        best=best,
        best_step=best_step,
        trained=k,
        parity=parity,
        parameters=sum(p.numel() for p in model.parameters()),
        history=history,
        config=cfg,
    )
    save_json(out / "selection.json", summary)
    return summary


def check_graph(out, config):
    teacher, _ = assets()
    b = dataset(out, config, ["train", "discovery"])
    report = []
    for mode, access, soft in [
        ("balanced", "native", False),
        ("one", "native", True),
        ("one", "fingerprint", False),
    ]:
        seed = 3370
        torch.manual_seed(seed)
        g = generator(seed + 101)
        cfg = dict(batch=64, mode=mode, access=access, soft=soft)
        model = MultiLaw(
            Config(
                max(bank["n"] for bank in b),
                b[0]["m"],
                NATIVE,
                512,
                4,
                width=64,
                depth=2,
                normalize_exchange=True,
            )
        ).cuda()
        runner = Backward(model, teacher, cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0006, fused=True)
        for key in [0, 3, 0, 1]:
            batch = training_batch(b[key], cfg, g)
            model.zero_grad(set_to_none=True)
            ref = backward(model, teacher, batch, cfg)
            grads = [
                x.grad.detach().clone() if x.grad is not None else None
                for x in model.parameters()
            ]
            loss = runner(batch)
            diffs = []
            for x, y in zip(model.parameters(), grads):
                if y is None:
                    assert x.grad is None
                    continue
                diffs.append((x.grad - y).abs().max())
            error = float(torch.stack(diffs).max())
            record = dict(
                mode=mode,
                access=access,
                soft=soft,
                law=key,
                loss=float(loss.mean()),
                loss_error=float((loss - ref).abs().max()),
                grad_error=error,
            )
            report.append(record)
            print(record, flush=True)
            if error > 5.0e-4 or record["loss_error"] > 2.0e-5:
                raise ValueError("CUDA graph mismatch")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        del model, runner, opt
    save_json(out / "parity.json", report)
    return report


def run(stage, out, config, commit):
    if stage == "recheck":
        return check_graph(out, config)
    if stage == "gelu":
        subject, _ = assets()
        if "arms" in config:
            import gc

            summary = {}
            common = {k: v for k, v in config.items() if k not in ("name", "arms")}
            for arm in config["arms"]:
                settings = {**common, **arm}
                name = settings["name"]
                dest = relpath(out, name)
                dest.mkdir(exist_ok=False)
                save_json(dest / "parent.json", dict(batch=out.name, config=settings))
                t = time.monotonic()
                summary[name] = train(dest, settings, commit, subject)
                save_json(
                    dest / "complete.json",
                    dict(elapsed=time.monotonic() - t, batch=out.name),
                )
                save_json(
                    out / "progress.json",
                    {k: v["best_step"] for k, v in summary.items()},
                )
                commit()
                gc.collect()
                torch.cuda.empty_cache()
            return summary
        return train(out, config, commit, subject)
    if stage == "score":
        from .evaluation import score

        return score(out, config, commit)
    raise ValueError(stage)
