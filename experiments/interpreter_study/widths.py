"""Transfer the same learned operations to unseen hidden widths, without adaptation."""

import time
import math
import torch
from torch.nn import functional as F
import numpy as np
from .lab import N, K, END, kernels, truth, law_panel, dkl, sample_cat
from .common import generator, readpt, save_json, sha, save_pt
from .meta import child
from .subject_access import model_for


def initialize(width, subjects, g, device):
    def noise(*shape):
        return torch.randn(subjects, *shape, device=device, generator=g)

    return (
        0.68 * noise(N, width),
        noise(width, width) / math.sqrt(width),
        0.07 * noise(width),
        noise(K, width) / math.sqrt(width),
        0.07 * noise(K),
    )


def apply(e, u, c, w, b):
    z = F.gelu(torch.bmm(F.gelu(e), u.transpose(1, 2)) + c[:, None])
    return torch.bmm(z, w.transpose(1, 2)) + b[:, None]


def modified(fields, case, g):
    e, u, c, w, b = fields
    n, h = b.shape[0], e.shape[-1]
    if case == "base":
        return fields
    if case == "large":
        b = b.clone()
        i = torch.arange(n, device=b.device)
        b[i, i % K] += 5
    elif case == "row":
        e = e.clone()
        e[:, -1] = e[:, 0]
    elif case == "rename":
        p, r = (
            torch.rand(n, h, device=e.device, generator=g).argsort(1) for _ in range(2)
        )
        e = e.gather(2, p[:, None].expand(-1, N, -1))
        u = u.gather(2, p[:, None].expand(-1, h, -1))
        u = u.gather(1, r[:, :, None].expand(-1, -1, h))
        c = c.gather(1, r)
        w = w.gather(2, r[:, None].expand(-1, K, -1))
    else:
        raise ValueError(case)
    return e, u, c, w, b


def fit_teacher(width, source, seed):
    n = len(source)
    dev = source.device
    initial = initialize(width, n, generator(seed + width, dev), dev)
    net = [torch.nn.Parameter(p) for p in initial]
    opt = torch.optim.AdamW(net, lr=0.012, weight_decay=0.008, fused=dev.type == "cuda")
    # The same source and all observed labels are paired across widths.
    g = generator(seed + 3017, dev)
    for step in range(1, END + 1):
        samples = sample_cat(source, torch.rand(n, N, 1, device=dev, generator=g))
        opt.zero_grad(set_to_none=True)
        logits = apply(*net)
        F.cross_entropy(logits.flatten(0, 1), samples.flatten()).backward()
        opt.param_groups[0]["lr"] = 0.012 * min(1.0, (1024 / step) ** 0.5)
        opt.step()
    return tuple(p.detach() for p in net)


@torch.no_grad()
def one(fields, models, g):
    cases = ("base", "large", "row", "rename")
    predictions = {k: [] for k in ["truth", *models]}
    for case in cases:
        X = modified(fields, case, g)
        law = law_panel(len(X[0]), X[0].device).double()
        for name, fn in [
            ("truth", apply),
            *((k, model.apply_layers) for k, model in models.items()),
        ]:
            probs = fn(*X).double().softmax(-1)
            y = truth(probs, law)
            if not torch.isfinite(y).all() or y.min() <= 0:
                raise ValueError("Invalid probability")
            torch.testing.assert_close(
                y.sum(1), torch.ones_like(y[:, 0]), atol=1e-9, rtol=1e-9
            )
            if case == "rename" and not name.startswith("rotate"):
                torch.testing.assert_close(
                    y, predictions[name][0], atol=1e-5, rtol=1e-5
                )
            predictions[name].append(y)
    return cases, {
        k: torch.stack(rows).log().cpu().numpy() for k, rows in predictions.items()
    }


def run(stage, out, cfg, commit):
    assert stage == "widths"
    models = {}
    locks = []
    for opts in cfg["arms"]:
        src = child(out, opts["name"])
        assert (src / "complete.json").exists()
        path = src / opts["file"]
        assert path.parent == src
        saved = readpt(path)
        model = model_for(saved["cfg"]).cuda().eval()
        model.load_state_dict(saved["model"])
        assert saved["cfg"]["access"] in ("wired", "edges")
        models[opts["key"]] = model
        locks.append(dict(**opts, sha=sha(path), step=saved["step"]))
    save_json(out / "locked.json", locks)
    seed = cfg["seed"]
    g = generator(seed)
    source = kernels(cfg["subjects"], g, "cuda")
    report = {}
    t = time.monotonic()
    for width in cfg["widths"]:
        fields = fit_teacher(width, source, seed)
        quality = dkl(source, apply(*fields).double().softmax(-1)).mean()
        cases, results = one(fields, models, g)
        path = out / f"metrics-width-{width}.npz"
        np.savez_compressed(path, **results)
        save_pt(out / f"teacher-{width}.pt", tuple(v.cpu() for v in fields))
        report[str(width)] = dict(
            width=width,
            source_kl=float(quality),
            cases=cases,
            models=locks,
            parameters=sum(a[0].numel() for a in fields),
            subjects=len(source),
            sha=sha(path),
            elapsed=time.monotonic() - t,
        )
        print(
            "width",
            width,
            "teacher excess",
            float(quality),
            "elapsed",
            round(time.monotonic() - t, 1),
            flush=True,
        )
        save_json(out / "results.json", report)
        commit()
    return report
