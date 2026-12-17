"""Paired prefix-conditional CE fits on a screened, chronological Qwen bank."""

from dataclasses import asdict, replace
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from experiments.rare_arc.qwen import native

from .reader import Reader, ReaderConfig, checked, compact, memory
from .fit import FitConfig, fit_pair
from .subject import Subject


def open_bank(parent):
    data = torch.load(parent / "bank.pt", map_location="cpu", weights_only=True)
    bc = data["config"]
    cfg = ReaderConfig(
        prefix=bc["prefix"], steps=bc["reasoning"], train_rows=bc["train"]
    )
    checked(data, cfg)
    return data, cfg


@torch.no_grad()
def verify_updates(data, subject):
    """Check the update chronology and measure policy drift on the next prompt."""
    if len(data["versions"]) != len(data["records"]):
        raise ValueError("Missing an adapter checkpoint")
    dev = subject.table.device
    rows = []
    before = data["initial"]
    for t, (record, after) in enumerate(zip(data["records"], data["versions"])):
        base = record["base"].to(dev)
        future = None
        if t + 1 < len(data["records"]):
            future = data["records"][t + 1]["base"][:, 0].to(dev)
        subject.adapter.load_state_dict(before)
        pre = subject.adapt(base)
        torch.testing.assert_close(pre, record["pre"].to(dev), atol=1e-4, rtol=1e-4)
        if future is not None:
            p = subject.logits(future).softmax(-1)
        subject.adapter.load_state_dict(after)
        post = subject.adapt(base)
        torch.testing.assert_close(post, record["post"].to(dev), atol=1e-4, rtol=1e-4)
        row = dict(step=t + 1, change_rms=float((post - pre).square().mean().sqrt()))
        if future is not None:
            q = subject.logits(future).softmax(-1)
            row["next_first_token_tv"] = float((p - q).abs().sum(-1).mean() / 2)
        rows.append(row)
        before = after
    torch.testing.assert_close(before, data["final"], atol=0, rtol=0)
    return rows


class Stream:
    def __init__(self, data, table, cfg, seed, batch=16):
        self.device = table.device
        self.cfg = cfg
        self.records = [compact(r, table, cfg) for r in data["records"]]
        self.train = [
            {k: r[k].to(self.device) for k in ("ids", "actions")}
            for r in data["queries"]
        ]
        self.valid = [
            {k: v.to(self.device) for k, v in r.items()} for r in data["validation"]
        ]
        self.n = len(self.train)
        self.batch = batch
        self.seed = seed
        self.eval_pos = [
            torch.randint(
                cfg.steps,
                (len(r["ids"]),),
                generator=torch.Generator().manual_seed(4455 + j),
            ).to(self.device)
            for j, r in enumerate(self.valid)
        ]

    def pack(self, t):
        return memory(self.records[max(0, t + 1 - self.cfg.history) : t + 1], self.cfg)

    def batch_at(self, i):
        # Each epoch visits every checkpoint and every trajectory once. Changing
        # the chronological sampling order cannot expose a future history row.
        r = i - 1
        slices = len(self.train[0]["ids"]) // self.batch
        if not slices or len(self.train[0]["ids"]) % self.batch:
            raise ValueError("Use a batch size dividing the sample panel")
        epoch, offset = divmod(r, self.n * slices)
        t = offset % self.n
        rows = self.train[t]
        group = offset // self.n
        g = torch.Generator().manual_seed(self.seed + 173 * epoch + t)
        idx = (
            torch.randperm(len(rows["ids"]), generator=g)
            .view(slices, -1)[group]
            .to(self.device)
        )
        pos = torch.randint(
            self.cfg.steps,
            (self.batch,),
            generator=torch.Generator().manual_seed(self.seed + 2_000_000 + i),
        ).to(self.device)
        return rows["ids"][idx], rows["actions"][idx], pos, self.pack(t)

    def losses(self, model, batch):
        ids, actions, pos, pack = batch
        c = self.cfg
        # Slice off all forced cue and action tokens. The last prefix position
        # has no attention edge to any sampled reasoning token, even in training.
        target = ids.gather(1, (pos + c.prefix)[:, None]).squeeze(1)
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            a, v = model(ids[:, : c.prefix + c.steps - 1], pack, pos + c.prefix - 1)
        return F.cross_entropy(a, actions), F.cross_entropy(v, target), a

    def loss(self, model, batch):
        a, v, _ = self.losses(model, batch)
        # One native conditional draw and one marginal action per trajectory.
        return (a + v) / 2

    @torch.no_grad()
    def validate(self, model):
        items = []
        for t, row in enumerate(self.valid):
            a, v, logits = self.losses(
                model, (row["ids"], row["actions"], self.eval_pos[t], self.pack(t))
            )
            items.append(torch.stack([a, v]))
        a, v = torch.stack(items).mean(0)
        return dict(ce=(a + v) / 2, action_ce=a, native_ce=v)


def calibration(model, stream, subject):
    """Compare full and stale histories on the same queries AFTER selection."""
    cfg = stream.cfg
    device = stream.device
    model.requires_grad_(False).eval()
    rows = []
    with torch.no_grad():
        for t, entry in enumerate(stream.valid):
            x = entry["ids"][:, : cfg.prefix]
            real = entry["diagnostic_probs"]
            ids = torch.arange(len(x), device=device)
            choices = entry["actions"]
            token, tap = stream.pack(t)
            stale = tap.clone()
            stale[:, :, subject.table.shape[1] :] = 0
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                pred = model(x, (token, tap)).softmax(-1)
                baseline = model(x, (token, stale)).softmax(-1)
                masked = model(
                    entry["ids"][:, : cfg.prefix + cfg.steps - 1],
                    (token, tap),
                    stream.eval_pos[t] + cfg.prefix - 1,
                )[0].softmax(-1)
            rows.append(
                torch.stack(
                    [
                        -(real * pred.log()).sum(-1).mean(),
                        -(real * baseline.log()).sum(-1).mean(),
                        (pred - baseline).abs().sum(-1).mean() / 2,
                        (pred - masked).abs().max(),
                        -pred[ids, choices].log().mean(),
                        -baseline[ids, choices].log().mean(),
                    ]
                )
            )
        vals = torch.stack(rows)
    # Different flash-attention sequence shapes can round the exact same
    # prefix computation differently in BF16. Also check equal-shape suffix swaps.
    row = stream.valid[-1]
    ids = row["ids"][:, : cfg.prefix + cfg.steps - 1]
    alt = ids.clone()
    alt[:, cfg.prefix :] = ids[:, cfg.prefix :].roll(1, 0)
    if not native.safe(alt).all():
        raise ValueError("Rejected shuffled suffix")
    with torch.no_grad(), torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        args = (stream.pack(stream.n - 1), stream.eval_pos[-1] + cfg.prefix - 1)
        a = model(ids, *args)[0]
        b = model(alt, *args)[0]
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    record = stream.records[-1]
    live = subject.adapt(record["base"])
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        logits = model(ids[:, : cfg.prefix], memory(stream.records, cfg, live))
    grads = torch.autograd.grad(
        F.cross_entropy(logits, row["actions"]), tuple(subject.adapter.parameters())
    )
    norm = torch.cat([g.flatten() for g in grads]).norm()
    if not (norm > 0 and norm.isfinite()):
        raise ArithmeticError("No usable history derivative")
    return dict(
        conditional_reference_ce=float(vals[:, 0].mean()),
        stale_conditional_reference_ce=float(vals[:, 1].mean()),
        history_tv=float(vals[:, 2].mean()),
        max_bf16_shape_gap=float(vals[:, 3].max()),
        action_ce=float(vals[:, 4].mean()),
        stale_action_ce=float(vals[:, 5].mean()),
        suffix_swap_logit_gap=float((a - b).abs().max()),
        live_grad_norm=float(norm),
    )


def run(out: Path, parent: Path, progress):
    torch.set_float32_matmul_precision("high")
    data, cfg = open_bank(parent)
    subject = Subject.load(rank=data["config"]["rank"])
    native.write(out / "updates.json", verify_updates(data, subject))
    subject.adapter.load_state_dict(data["final"])
    source = parent.name
    start = time.monotonic()
    seeds = (1758, 1759)
    report = dict(source=source, reader=asdict(cfg), seeds=seeds, runs={})
    for s in seeds:
        torch.manual_seed(s)
        net = Reader(subject.table, cfg).cuda()
        panels = Stream(data, subject.table, cfg, seed=8310)
        directory = out / str(s)
        fitcfg = FitConfig(
            steps=1536,
            check=64,
            lr=0.0008,
            min_steps=384,
            min_delta=0.003,
            patience=5,
            seed=s,
        )

        def log(r):
            progress(
                dict(
                    stage="training",
                    seed=s,
                    step=r["step"],
                    ce=r["ce"],
                    best=r["best"],
                    converged=r["converged"],
                    stalled=r["stalled"],
                )
            )

        models, r = fit_pair(
            net,
            panels.batch_at,
            panels.loss,
            panels.validate,
            directory,
            fitcfg,
            progress=log,
        )
        if not r["converged"]:
            models, r = fit_pair(
                net,
                panels.batch_at,
                panels.loss,
                panels.validate,
                directory,
                replace(fitcfg, steps=4096),
                resume=True,
                progress=log,
            )
        if not r["converged"]:
            raise RuntimeError(
                "Continue estimator fitting before running any downstream optimization"
            )
        diagnostics = {k: calibration(m, panels, subject) for k, m in models.items()}
        report["runs"][str(s)] = {k: v for k, v in r.items() if k != "history"}
        report["runs"][str(s)]["diagnostics"] = diagnostics
        native.write(out / f"trace_{s}.json", r["history"])
        native.write(out / "rates.json", report)
        del net, models, panels
    report["converged"] = True
    native.write(out / "rates.json", report)
    return dict(stage="fit_done", source=source, seconds=time.monotonic() - start)
