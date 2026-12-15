"""Pretrain controlled subjects, co-train an interpreter, and test transfer after freezing."""

import gc
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from .common import generator, save_pt, readpt, save_json, sha
from .lab import (
    N,
    S,
    END,
    DEV,
    TRAIN,
    SNAPS,
    random_parameters,
    sources,
    network,
    truth,
    law_panel,
    sample_cat,
    dkl,
    permute_hidden,
    kernels,
)
from .subject_access import model_for, batch_draw, loss, distribution, local_transition


def settings(cfg):
    args = dict(
        width=64,
        depth=2,
        mode="direct",
        access="weights",
        seed=76543,
        lr=0.001,
        pair=8,
        batch=128,
        subjects=64,
        order="interleaved",
        steps=16384,
        interval=512,
        graph=True,
        law_mix=True,
        warmup=256,
        paired=True,
        dormant=False,
    )
    args.update(cfg)
    args["m"] = 1 if args["mode"] == "local" else 4
    if args["dormant"] and args["m"] != 1:
        raise ValueError("Dormant experiments are local")
    assert 1 <= args["subjects"] and args["batch"] % args["pair"] == 0
    if args.get("across_time"):
        assert args["mode"] == "local" and args["order"] == "interleaved"
        assert args["paired"] and END % args["pair"] == 0
        assert 1 < args["pair"] <= END // args.get("stride", 1)
    if args.get("penalty"):
        assert args["mode"] == "local" and args["paired"]
        assert args["penalty"] in ("delta", "level")
        assert args["access"] not in ("wired", "edges")
    return args


def stream_inputs(cfg, bank, j, device="cuda", actual=None):
    # All stochastic inputs are coupled by minibatch index, independently of its
    # chronological or shuffled position in the training run.
    g = generator(cfg["seed"] * 1009 + j + 301, device)
    b = cfg["batch"]
    s = cfg["subjects"]
    t = j * END // cfg["steps"]
    if cfg["order"] == "fixed":
        t = END
    if cfg["order"] == "live":
        t = j
    if cfg.get("complete_groups"):
        assert b % s == 0
        sid = torch.arange(b, device=device) % s
    else:
        sid = torch.randint(s, (b,), device=device, generator=g)
    if actual is not None:
        params, raw, hidden = actual
        p, logits, states = (
            v.detach().index_select(0, sid) for v in (params, raw, hidden)
        )
    else:
        if cfg.get("across_time"):
            size = cfg["pair"]
            # Each group sees a single model and context at evenly spaced
            # stages of training. Across a full cycle every time is equally frequent.
            sid = sid[::size].repeat_interleave(size)
            offset = (torch.arange(b, device=device) % size) * (END // size)
            times = ((offset + t) % END) // cfg.get("stride", 1)
            p = bank[times, sid]
        else:
            p = bank[t // cfg.get("stride", 1)].index_select(0, sid)
        if cfg.get("symmetry"):
            p = permute_hidden(p, generator(cfg["seed"] * 503 + j + 100103, device))
        if cfg.get("edit_sd"):
            r = generator(cfg["seed"] * 1003 + j + 8128, device)
            p[:, -4:] += torch.randn(b, 4, generator=r, device=device) * cfg["edit_sd"]
        logits, states = network(p)
    paired = cfg["paired"]
    ng = b // cfg["pair"] if paired else b
    law = law_panel(ng, device)
    if cfg["law_mix"] and not cfg["dormant"]:
        mix = law_panel(ng, device, "train", g)
        choice = torch.rand(ng, 1, device=device, generator=g) < 0.5
        law = torch.where(choice, mix, law)
    if paired:
        law = law.repeat_interleave(cfg["pair"], dim=0)
    if cfg["dormant"]:
        law[:, -1] = 0
        law = law / law.sum(1, keepdim=True)
    draw = batch_draw(cfg, p, logits, law, g, paired)
    return (p, logits, states, law, *draw)


def backward(model, cfg, tensors):
    p, logits, states, law, *draw = tensors
    obj = loss(model, cfg, p, logits, states, draw, law)
    obj.mean().backward()
    return obj.detach()


class Step:
    def __init__(self, model, cfg, step_function=backward):
        self.model = model
        self.cfg = cfg
        self.backward = step_function
        self.opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=True)
        self.graph = None

    def call(self, inputs):
        if not self.cfg["graph"]:
            self.opt.zero_grad(set_to_none=True)
            return self.backward(self.model, self.cfg, inputs)
        if self.graph is None:
            self.static = tuple(x.clone() if x is not None else None for x in inputs)
            self.graph = torch.cuda.CUDAGraph()
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    self.opt.zero_grad(set_to_none=True)
                    self.backward(self.model, self.cfg, self.static)
                self.opt.zero_grad(set_to_none=True)
                with torch.cuda.graph(self.graph, stream=st):
                    self.values = self.backward(self.model, self.cfg, self.static)
            torch.cuda.current_stream().wait_stream(st)
        for a, b in zip(self.static, inputs, strict=True):
            if a is not None:
                a.copy_(b)
        self.graph.replay()
        return self.values.clone()

    def __call__(self, inputs, i):
        self.opt.param_groups[0]["lr"] = (
            self.cfg["lr"]
            * min(1.0, i / self.cfg["warmup"])
            * min(1.0, (4096 / i) ** 0.5)
        )
        if i == 1 and self.cfg["graph"]:
            from .common import validate_backward

            obj, self.parity = validate_backward(
                self.model,
                lambda: self.backward(self.model, self.cfg, inputs),
                lambda: self.call(inputs),
            )
            print("initial graph parity", self.parity, flush=True)
        else:
            obj = self.call(inputs)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return torch.cat([obj, norm.view(1)])


@torch.no_grad()
def validate(model, p, opts):
    law = law_panel(len(p), p.device)
    trans = network(p)[0].double().softmax(-1)
    if opts["dormant"]:
        law[:, -1] = 0
        law = law / law.sum(1, keepdim=True)
        q = local_transition(model, p, law)[:, :-1]
        a = trans[:, :-1]
        return dict(
            kl=float(dkl(a, q).mean()), entropy=float(-(a * a.log()).sum(-1).mean())
        )
    expected = truth(trans, law.double())
    pred = distribution(model, p, law)
    assert (pred.sum(1) - 1).abs().max() < 1.0e-6
    result = dict(
        kl=float(dkl(expected, pred).mean() / 4),
        entropy=float(-(expected * expected.log()).sum(1).mean() / 4),
    )
    if opts["mode"] == "local":
        result["local_kl"] = float(dkl(trans, local_transition(model, p, law)).mean())
    return result


def child(out, name):
    if Path(name).name != name or name in (".", ".."):
        raise ValueError(name)
    return out.parent / name


def run(stage, out, cfg, commit):
    if stage == "teachers":
        return teacher_run(out, cfg, commit)
    teacher = child(out, cfg["teachers"])
    if stage == "more":
        return additional_subjects(out, teacher, cfg, commit)
    if stage == "meta_eval":
        from .interventions import evaluate

        return evaluate(out, cfg, teacher, commit)
    if stage != "meta":
        raise ValueError(stage)
    location = child(out, cfg["more"]) if cfg.get("more") else teacher
    (bank,) = load_files(location, ["history"])
    common = {k: v for k, v in cfg.items() if k not in ("arms", "name")}
    report = {}
    for arm in cfg["arms"]:
        options = {**common, **arm}
        assert options.get("subjects", TRAIN) <= bank.shape[1] - DEV
        options["stride"] = END // (bank.shape[0] - 1)
        assert options["stride"] * (bank.shape[0] - 1) == END
        dest = child(out, arm["name"])
        dest.mkdir(exist_ok=False)
        save_json(dest / "parent.json", dict(batch=out.name, config=options))
        result = training(dest, options, bank, commit)
        save_json(
            dest / "complete.json",
            dict(batch=out.name, seconds=result["history"][-1]["seconds"]),
        )
        report[dest.name] = result
        save_json(out / "summary.json", report)
        commit()
        gc.collect()
        torch.cuda.empty_cache()
    return report


def teacher_run(out, cfg, commit):
    """Run the real joint loop. Re-run the independent teacher alone as a trajectory check."""
    seed = cfg.get("seed", 76543)
    g = generator(seed + 1)
    params = random_parameters(S, g, "cuda")
    original, shift = sources(g, "cuda")
    live = settings(
        dict(
            name="online",
            seed=seed,
            steps=END,
            mode="local",
            order="live",
            complete_groups=True,
            batch=128,
            pair=64,
            access=cfg.get("access", "weights"),
            width=cfg.get("width", 64),
        )
    )
    torch.manual_seed(seed)
    net = model_for(live).cuda()
    interpreter = Step(net, live)
    bank = torch.empty(END + 1, TRAIN + DEV, params.shape[1], device="cuda")
    snapshots = {}
    checkpoints = []
    live_loss = []
    timings = {}
    sample_seed = seed + 4701
    for replay in [False, True]:
        p = torch.nn.Parameter(params.clone())
        optim = torch.optim.AdamW([p], lr=0.012, weight_decay=0.008, fused=True)
        data_g = generator(sample_seed)
        start = time.monotonic()
        for t in range(6145 if not replay else END + 1):
            if replay:
                difference = (p.detach()[: TRAIN + DEV] - bank[t]).abs().max()
                if t in SNAPS and float(difference) > 0:
                    raise ValueError(f"Teacher path changed at {t}")
                if t == END:
                    torch.cuda.synchronize()
                    timings["pretrain_only_seconds"] = time.monotonic() - start
                    break
            if t <= END and not replay:
                bank[t].copy_(p.detach()[: TRAIN + DEV])
            source = original if t < 4096 else shift
            logits, states = network(p)
            if not replay and t in SNAPS:
                snapshots[t] = p.detach().clone()
                with torch.no_grad():
                    q = logits.double().softmax(-1)
                    pop = float(dkl(original[:TRAIN], q[:TRAIN]).mean())
                    row = dict(
                        step=t,
                        teacher_kl=pop,
                        teacher_shift_kl=float(dkl(shift[:TRAIN], q[:TRAIN]).mean()),
                        seconds=time.monotonic() - start,
                    )
                    if t <= END:
                        now = validate(net, p.detach()[TRAIN : TRAIN + DEV], live)
                        row.update(now)
                        row["loss"] = (
                            float(torch.stack(live_loss).mean()) if live_loss else None
                        )
                        live_loss.clear()
                        save_pt(
                            out / f"online-{t}.pt",
                            dict(model=net.state_dict(), cfg=live, step=t),
                        )
                    checkpoints.append(row)
                    print(
                        "subjects",
                        t,
                        "source excess",
                        round(pop, 5),
                        "estimator excess",
                        round(row.get("kl", -1), 5),
                        flush=True,
                    )
                    if t == END:
                        torch.cuda.synchronize()
                        timings["joint_seconds"] = time.monotonic() - start
                save_json(out / "curve.json", checkpoints)
            if t == 6144:
                break
            # Each of the 16 contexts supplies one next symbol per teacher per update.
            token = sample_cat(
                source, torch.rand(S, N, 1, device="cuda", generator=data_g)
            )
            if not replay and t < END:
                inputs = stream_inputs(live, None, t, actual=(p, logits, states))
                obj = interpreter(inputs, t + 1)
                live_loss.append(obj[:-1].mean())
                if t == 0 and p.grad is not None:
                    raise RuntimeError("Unwanted interpreter gradient")
            optim.zero_grad(set_to_none=True)
            F.cross_entropy(logits.flatten(0, 1), token.flatten()).backward()
            optim.param_groups[0]["lr"] = 0.012 * min(1.0, (1024 / (1 + t)) ** 0.5)
            optim.step()
    save_pt(out / "history.pt", bank.cpu())
    save_pt(
        out / "subjects.pt",
        dict(
            snapshots={j: v.cpu() for j, v in snapshots.items()},
            source=original.cpu(),
            shift=shift.cpu(),
        ),
    )
    info = dict(
        seed=seed,
        timings=timings,
        online=live,
        curve=checkpoints,
        train_samples_per_teacher=END * N,
        teacher_params=params.shape[1],
        interpreter_params=sum(w.numel() for w in net.parameters()),
        samples_per_update=N * S,
        exact_replay=True,
        sha={n: sha(out / (n + ".pt")) for n in ("history", "subjects")},
    )
    if cfg.get("compare"):
        # Compare full training paths and held-out teachers, not serialization hashes.
        history0, raw0 = load_files(child(out, cfg["compare"]), ["history", "subjects"])
        torch.testing.assert_close(history0, bank, atol=0, rtol=0)
        for key, params in snapshots.items():
            torch.testing.assert_close(raw0["snapshots"][key], params, atol=0, rtol=0)
        info["identical_subjects"] = cfg["compare"]
    save_json(out / "summary.json", info)
    commit()
    return info


def additional_subjects(out, teacher, cfg, commit):
    """An additional cohort, with the first 64 teachers and dev endpoints held fixed."""
    g = generator(cfg.get("seed", 85739))
    total = cfg.get("total", 2048)
    count = total - TRAIN
    stride = cfg.get("stride", 16)
    assert count > 0 and END % stride == 0
    (history,) = load_files(teacher, ["history"])
    params = torch.nn.Parameter(random_parameters(count, g, "cuda"))
    source = kernels(count, g, "cuda")
    bank = torch.empty(1 + END // stride, total + DEV, params.shape[1], device="cuda")
    bank[:, :TRAIN] = history[::stride, :TRAIN]
    bank[:, total:] = history[::stride, TRAIN:]
    opt = torch.optim.AdamW([params], lr=0.012, weight_decay=0.008, fused=True)
    start = time.monotonic()
    curve = []
    for step in range(END + 1):
        logits, _ = network(params)
        if step % stride == 0:
            bank[step // stride, TRAIN:total] = params.detach()
        if step % 256 == 0:
            error = float(dkl(source, logits.detach().double().softmax(-1)).mean())
            curve.append(dict(step=step, kl=error, seconds=time.monotonic() - start))
            print("additional teachers", step, error, flush=True)
        if step == END:
            break
        labels = sample_cat(source, torch.rand(count, N, 1, device="cuda", generator=g))
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(logits.flatten(0, 1), labels.flatten()).backward()
        opt.param_groups[0]["lr"] = 0.012 * min(1.0, (1024 / (1 + step)) ** 0.5)
        opt.step()
    save_pt(out / "history.pt", bank.cpu())
    result = dict(curve=curve, config=cfg, sha=dict(history=sha(out / "history.pt")))
    save_json(out / "summary.json", result)
    commit()
    return result


def load_files(path, names):
    if not (path / "complete.json").exists():
        raise ValueError("Incomplete teacher run")
    meta = json.loads((path / "summary.json").read_text())
    result = []
    for name in names:
        file = path / (name + ".pt")
        if sha(file) != meta["sha"][name]:
            raise ValueError("Training bank changed")
        result.append(readpt(file, "cuda"))
    return result


def training(out, opts, bank, commit):
    cfg = settings(opts)
    torch.manual_seed(cfg["seed"])
    model = model_for(cfg).cuda()
    runner = Step(model, cfg)
    steps = cfg["steps"]
    if cfg["order"] == "interleaved":
        order = torch.randperm(
            steps, generator=generator(cfg["seed"] + 199, "cpu")
        ).tolist()
    elif cfg["order"] in ("ordered", "fixed", "live"):
        order = range(steps)
    else:
        raise ValueError("Unknown training order")
    t0 = time.monotonic()
    track = []
    losses = []
    best = float("inf")
    parameters = sum(w.numel() for w in model.parameters())
    print(
        "start",
        out.name,
        cfg["mode"],
        cfg["access"],
        cfg["order"],
        parameters,
        flush=True,
    )
    for it, j in enumerate(order, 1):
        inputs = stream_inputs(cfg, bank, j)
        values = runner(inputs, it)
        losses.append(values)
        if it != steps and it not in (1, 64, 128, 256) and it % cfg["interval"]:
            continue
        model.eval()
        block = torch.stack(losses)
        if not torch.isfinite(block).all():
            raise FloatingPointError(out.name)
        row = dict(
            step=it,
            loss=float(block[:, :-1].mean()),
            max_grad=float(block[:, -1].max()),
            **validate(model, bank[-1, -DEV:], cfg),
        )
        row["nll"] = row["kl"] + row["entropy"]
        row["seconds"] = time.monotonic() - t0
        track.append(row)
        if it in (4096, 8192, 16384, 32768) and cfg["interval"] <= 1024:
            from .forecast import lock

            save_json(
                out / f"forecast-{it}.json",
                lock(track, it, "nll", floor=row["entropy"]),
            )
        if row["kl"] < best:
            best = row["kl"]
            beststep = it
            save_pt(out / "best.pt", dict(model=model.state_dict(), cfg=cfg, step=it))
        if it in cfg.get("retain", []):
            save_pt(
                out / f"at-{it}.pt", dict(model=model.state_dict(), cfg=cfg, step=it)
            )
        if it == steps or it % 2048 == 0:
            print(
                out.name,
                it,
                "dev KL",
                round(row["kl"], 6),
                "seconds",
                round(row["seconds"], 2),
                flush=True,
            )
            save_json(out / "progress.json", track)
        losses.clear()
        model.train()
    save_pt(out / "last.pt", dict(model=model.state_dict(), cfg=cfg, step=steps))
    result = dict(
        config=cfg, history=track, best=best, best_step=beststep, params=parameters
    )
    save_json(out / "selection.json", result)
    return result
