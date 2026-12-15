"""Within- and across-domain next-token transfer on Qwen. Hold the prompt fixed at scoring."""

import gc
import json
import math
import time
from pathlib import Path
import torch
import numpy as np

from .common import generator, readpt, safe, save_pt, save_json, sha
from .dual import MultiLaw, Config
from .qdata import M, VOCAB


def child(out, name):
    if Path(name).name != name or name in (".", ".."):
        raise ValueError(name)
    return out.parent / name


def load_banks(out, cfg, test=False):
    src = child(out, cfg["data"])
    if not (src / "complete.json").exists():
        raise ValueError("Unfinished data preparation")
    info = json.loads((src / "data.json").read_text())
    domains = ["test"] if test else [cfg["context"]]
    if cfg.get("fraction", 0) and not test:
        domains.append("on")
    banks = []
    for ix, key in enumerate(sorted(info)):
        record = info[key]
        n = record["n"]
        b = dict(name=key, n=n)
        for arm in domains:
            path = src / f"{key}-{arm}.pt"
            if sha(path) != record["files"][arm]["sha256"]:
                raise ValueError("Changed Qwen bank")
            item = readpt(path, "cuda")
            ids = item["tokens"].long()
            if not safe(ids).all():
                raise ValueError("Unscreeened rows")
            if test:
                b.update(tokens=ids, length=item["length"].long())
                continue
            labels = ids[:, n:] if cfg.get("posted") else item["labels"].long()
            if cfg.get("posted") and arm != "on":
                raise ValueError("Off-policy target must come from Qwen")
            valid = item["valid"]
            size = record["train"]
            train = valid[:size].nonzero()
            dev = valid[size:].nonzero()
            dev[:, 0] += size
            ixg = generator(890 + ix)
            perm = torch.randperm(len(dev), device="cuda", generator=ixg)
            b[arm] = dict(
                tokens=ids,
                tape=item["tape"],
                targets=labels,
                train=train,
                dev=dev[perm[: cfg["dev_size"]]],
                size=size,
            )
        banks.append(b)
    return banks


def sample(bank, cfg, g):
    b, n = cfg["batch"], bank["n"]
    dev = "cuda"
    pos = torch.arange(n + M, device=dev)[None]
    active = cfg.get("access", "native") == "native"

    def uniform():
        return torch.rand(b, device=dev, generator=g)

    select, peer1, peer2, mixed, keep = (uniform() for _ in range(5))

    def rows(domain):
        panel = bank[domain]
        sample = (
            (select * len(panel["train"])).long().clamp_max(len(panel["train"]) - 1)
        )
        i, j = panel["train"].index_select(0, sample).unbind(1)
        cut = n + j
        ids = panel["tokens"].index_select(0, i)
        y = panel["targets"][i, j]
        target = ids.scatter(1, cut[:, None], y[:, None])

        def prompt(u):
            ix = (u * panel["size"]).long().clamp_max(panel["size"] - 1)
            return panel["tokens"].index_select(0, ix)[:, :n]

        peers = torch.cat([prompt(peer1), prompt(peer2)], 1)
        native = panel["tape"].index_select(0, i) if active else None
        return ids, cut, target, peers, native

    own = rows(cfg["context"])
    if cfg.get("fraction"):
        mix = rows("on")
        own = tuple(
            torch.where((mixed < cfg["fraction"]).view(b, *([1] * (a.dim() - 1))), c, a)
            if a is not None
            else None
            for a, c in zip(own, mix, strict=True)
        )
    ids, cut, target, peers, native = own
    if native is not None:
        native = native.masked_fill((keep < cfg["dropout"])[:, None, None, None], 0)
    hidden = pos >= cut[:, None]
    return (
        ids,
        hidden,
        torch.zeros(1, dtype=torch.long, device=dev),
        native,
        peers,
        pos == cut[:, None],
        target,
        cut,
    )


def gradients(model, args):
    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        value = model.loss_by_role(*args)
    value.mean().backward()
    return value.detach()


class Graph:
    def __init__(self, model):
        self.model = model
        self.graphs = {}

    def __call__(self, args):
        n = args[0].size(1)
        model = self.model
        if n not in self.graphs:
            static = tuple(x.clone() if x is not None else None for x in args)
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    model.zero_grad(set_to_none=True)
                    gradients(model, static)
                model.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=st):
                    terms = gradients(model, static)
            torch.cuda.current_stream().wait_stream(st)
            self.graphs[n] = (
                graph,
                static,
                terms,
                tuple(p.grad for p in model.parameters()),
            )
        graph, static, terms, grads = self.graphs[n]
        for a, x in zip(static, args, strict=True):
            if x is not None:
                a.copy_(x)
        for p, w in zip(model.parameters(), grads, strict=True):
            p.grad = w
        graph.replay()
        return terms.clone()


@torch.no_grad()
def term(model, ids, cut, target):
    pos = torch.arange(ids.size(1), device=ids.device)
    law = torch.zeros(1, dtype=torch.long, device=ids.device)
    h = model(ids, pos[None] >= cut[:, None], law)
    h = h[torch.arange(len(h), device=h.device), cut]
    return -model.head.logp(h, target)


@torch.no_grad()
def dev(model, banks, cfg):
    panel = []
    for b in banks:
        arm = b[cfg["context"]]
        i, j = arm["dev"].unbind(1)
        batch = arm["tokens"][i]
        y = arm["targets"][i, j]
        panel.append(term(model, batch, b["n"] + j, y).mean())
    return torch.stack(panel).cpu().tolist()


def train(out, overrides, commit):
    cfg = dict(
        dict(
            seed=51274,
            batch=64,
            width=64,
            depth=2,
            steps=32768,
            lr=0.0006,
            interval=1024,
            dropout=0.5,
            access="native",
            dev_size=256,
            context="on",
        ),
        **overrides,
    )
    banks = load_banks(out, cfg)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    g = generator(seed + 4)
    orderg = generator(seed + 5, "cpu")
    spec = Config(
        max(b["n"] for b in banks),
        M,
        VOCAB,
        64,
        2,
        width=cfg["width"],
        depth=cfg["depth"],
        normalize_exchange=True,
    )
    model = MultiLaw(spec, 1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=True)
    graph = Graph(model)
    order = []
    track = []
    best = math.inf
    buf = []
    start = 0
    if cfg.get("resume"):
        parent = child(out, cfg["resume"])
        if not (parent / "complete.json").is_file():
            raise ValueError("Qwen source checkpoint incomplete")
        saved = readpt(parent / "last.pt")
        for key in sorted(set(saved["cfg"]) | set(cfg)):
            if key not in ("name", "steps", "resume", "retain") and saved["cfg"].get(
                key
            ) != cfg.get(key):
                raise ValueError(f"Qwen resume changed {key}")
        selected = json.loads((parent / "selection.json").read_text())
        start = saved["step"]
        track = selected["history"]
        assert start == track[-1]["step"] and start < cfg["steps"]
        best, step = selected["best"], selected["best_step"]
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        g.set_state(saved["g"])
        orderg.set_state(saved["orderg"])
        order = saved["order"]
        model.eval()
        delta = float(
            np.abs(np.array(dev(model, banks, cfg)) - track[-1]["prompt"]).max()
        )
        if delta > 5e-5:
            raise ValueError(f"Qwen development mismatch {delta}")
        print("Restored Qwen", start, "max prompt difference", delta, flush=True)
        save_pt(out / "best.pt", readpt(parent / "best.pt"))
        model.train()
        del saved
    t0 = time.monotonic()
    print("train Qwen", out.name, cfg, flush=True)
    for it in range(start + 1, cfg["steps"] + 1):
        if not order:
            order = torch.randperm(len(banks), generator=orderg).tolist()
        b = banks[order.pop()]
        inputs = sample(b, cfg, g)
        opt.param_groups[0]["lr"] = (
            cfg["lr"] * min(it / 512, 1.0) * min(1.0, math.sqrt(8192 / it))
        )
        if it == start + 1:
            model.zero_grad(set_to_none=True)
            ref = gradients(model, inputs)
            grads = [
                p.grad.clone() if p.grad is not None else None
                for p in model.parameters()
            ]
        obj = graph(inputs)
        if it == start + 1:
            torch.testing.assert_close(obj, ref)
            for w, v in zip(model.parameters(), grads, strict=True):
                torch.testing.assert_close(w.grad, v, rtol=5.0e-4, atol=5.0e-5)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        buf.append(torch.cat((obj, norm[None])))
        if it not in (1, 128, 512, cfg["steps"]) and it % cfg["interval"] != 0:
            continue
        model.eval()
        losses = dev(model, banks, cfg)
        block = torch.stack(buf)
        if not torch.isfinite(block).all():
            raise FloatingPointError("Nonfinite train metric")
        row = dict(
            step=it,
            nll=float(np.mean(losses)),
            prompt=losses,
            train_by_role=block[:, :-1].mean(0).tolist(),
            grad_max=float(block[:, -1].max()),
            seconds=time.monotonic() - t0,
            gb=torch.cuda.max_memory_allocated() / 1e9,
        )
        track.append(row)
        if it in (4096, 8192, 16384, 32768, 65536, 131072):
            from .forecast import lock

            save_json(out / f"forecast-{it}.json", lock(track, it))
        if row["nll"] < best:
            best = row["nll"]
            step = it
            save_pt(
                out / "best.pt",
                dict(model=model.state_dict(), cfg=cfg, spec=vars(spec), step=it),
            )
        if it == cfg["steps"] or it in cfg.get("retain", []):
            save_pt(
                out / f"at-{it}.pt",
                dict(model=model.state_dict(), cfg=cfg, spec=vars(spec), step=it),
            )
        if it % 4096 == 0 or it == cfg["steps"]:
            save_pt(
                out / "last.pt",
                dict(
                    model=model.state_dict(),
                    cfg=cfg,
                    spec=vars(spec),
                    step=it,
                    optimizer=opt.state_dict(),
                    g=g.get_state(),
                    order=order,
                    orderg=orderg.get_state(),
                ),
            )
            commit()
        print(
            out.name,
            it,
            "dev",
            round(row["nll"], 4),
            "train",
            round(np.mean(row["train_by_role"]), 4),
            "seconds",
            round(row["seconds"], 1),
            "gb",
            round(row["gb"], 2),
            flush=True,
        )
        save_json(out / "history.json", track)
        buf.clear()
        model.train()
    result = dict(
        config=cfg,
        history=track,
        best=best,
        best_step=step,
        parameters=sum(p.numel() for p in model.parameters()),
        positions={b["name"]: len(b[cfg["context"]]["train"]) for b in banks},
    )
    save_json(out / "selection.json", result)
    return result


def run(stage, out, cfg, commit):
    if stage == "qscore":
        from .qscore import evaluate

        return evaluate(out, cfg, commit)
    if stage != "qtrain":
        raise ValueError(stage)
    common = {k: v for k, v in cfg.items() if k not in ("name", "arms")}
    report = {}
    for arm in cfg["arms"]:
        dest = child(out, arm["name"])
        dest.mkdir(exist_ok=False)
        options = {**common, **arm}
        save_json(dest / "parent.json", dict(batch=out.name, config=options))
        report[dest.name] = train(dest, options, commit)
        save_json(dest / "complete.json", dict(batch=out.name))
        save_json(out / "progress.json", report)
        gc.collect()
        torch.cuda.empty_cache()
        commit()
    return report
