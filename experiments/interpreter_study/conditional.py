"""Integrate the next token as well as the prompt for a low-noise KL check.

The preceding prefix remains a sample from the subject's marginal. All arrays
here are evaluation-only and no checkpoint selection depends on these queries.
"""

import json
import time
import torch
from .real_data import assets, load_second, log_factors, last_states, readout
from .common import sha, save_pt, readpt, save_json, safe
from .gelu import dataset, relpath
from .evaluation import load_reference, output_arrays
from .dual import full_logp


def prefix_weights(cumulative):
    raw = torch.zeros_like(cumulative)
    raw[:, 1:] = cumulative[:, :-1]
    return raw.softmax(0)


def mix(probs, weights):
    # [support, horizon, vocabulary] times [support, horizon].
    return (
        torch.bmm(
            weights.T.contiguous().to(probs.dtype)[:, None],
            probs.transpose(0, 1),
        )
        .squeeze(1)
        .double()
    )


def normalized(a):
    if (a <= 0).any() or (a.sum(-1) - 1).abs().max() > 5e-5:
        raise ArithmeticError("Unsafe precision in conditional table")
    return a / a.sum(-1, keepdim=True)


def kl(p, q):
    return (p * (p.log() - q.log())).sum(-1)


def compute_one(model, x, y, before, alt):
    n, m = len(x), len(y)
    q = y.expand(n, -1)
    all_ids = torch.cat([x, q], 1)
    assert safe(all_ids).all()
    z = last_states(model, all_ids[:, :-1], m)
    teacher = readout(model, z).log_softmax(-1)
    p = teacher.exp()
    true = normalized(mix(p, before))
    independent = normalized(p.mean(0).double())
    alternate = normalized(mix(p, alt))
    entropy = -(true * true.log()).sum(-1)
    h_x = (-(p * teacher).sum(-1).double() * before).sum(0)
    return true.float(), dict(
        entropy=entropy,
        hidden=h_x,
        info=entropy - h_x,
        independent=kl(true, independent),
        alternate=kl(true, alternate),
    )


@torch.no_grad()
def run(stage, out, cfg, commit):
    assert stage == "conditional"
    model, _ = assets()
    other, _ = load_second()
    banks = dataset(out, dict(data=cfg["data"]), ["test", "support"])
    report = {}
    all_metrics = []
    start = time.monotonic()
    for b in banks:
        ref = load_reference(out, cfg, b)
        x = b["support"]
        q = ref["q"][:128]
        torch.testing.assert_close(q, b["test"][:128, b["n"] :])
        assert (ref["kind"][:128] == 0).all()
        lp = ref["log_by_input"][: len(q)]
        rows = []
        results = []
        for i, y in enumerate(q):
            assert safe(torch.cat([x, y.expand(len(x), -1)], 1)).all()
            alt = log_factors(other, x, y.expand(len(x), -1)).cumsum(1)
            row, result = compute_one(
                model, x, y, prefix_weights(lp[i]), prefix_weights(alt)
            )
            rows.append(row)
            results.append(result)
        p = torch.stack(rows)
        truth = p.gather(-1, q[:, :, None]).squeeze(-1).log().double().cumsum(-1)
        err = float((truth - ref["truth"][: len(q)]).abs().max())
        torch.testing.assert_close(truth, ref["truth"][: len(q)], atol=2e-4, rtol=1e-6)
        first = ref["first"][None].expand(len(q), -1)
        torch.testing.assert_close(
            p[:, 0].double().log(), first.log(), atol=2e-4, rtol=1e-6
        )
        record = {k: torch.stack([r[k] for r in results]) for k in results[0]}
        assert record["info"].min() > -2e-5
        assert record["independent"][:, 0].abs().max() < 1e-6
        path = out / (b["law"] + "-conditional.pt")
        save_pt(path, dict(y=q.cpu(), p=p.cpu()))
        report[b["law"]] = dict(
            sha=sha(path),
            error=err,
            elapsed=time.monotonic() - start,
            means={k: float(z.mean()) for k, z in record.items()},
        )
        all_metrics.append(record)
        save_json(out / "conditional.json", report)
        print(
            "integrated",
            b["law"],
            "prefixes",
            len(q),
            "check",
            err,
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if b["id"] % 2:
            commit()
    output_arrays(out / "metrics-conditional.npz", all_metrics)
    return report


def load_conditional(out, cfg, b, ref):
    path = relpath(out, cfg["conditional"])
    assert (path / "complete.json").exists()
    src = json.loads((path / "manifest.json").read_text())["config"]
    assert all(src[k] == cfg[k] for k in ("data", "reference"))
    saved = path / (b["law"] + "-conditional.pt")
    expected = json.loads((path / "conditional.json").read_text())[b["law"]]["sha"]
    assert sha(saved) == expected
    values = readpt(saved, "cuda")
    torch.testing.assert_close(values["y"], ref["q"][:128])
    return values["p"]


def marginalized_kl(model, ids, law, n, p, factors):
    # Apply the isolated receiver at each cut. No teacher features enter prediction.
    m = ids.shape[1] - n
    pos = torch.arange(n + m, device=ids.device)[None]
    out = []
    for j in range(m):
        last = n + j + 1 if model.cfg.outputs == 1 else n + m
        tokens = ids[:, :last]
        visible = pos[:, :last]
        mask = ((visible < n) | (visible >= n + j)).expand_as(tokens)
        h = model(tokens, mask, law)[:, n + j]
        logq = full_logp(model.head, h).double()
        torch.testing.assert_close(
            logq.gather(1, ids[:, n + j : n + j + 1])[:, 0],
            factors[:, j],
            rtol=2e-5,
            atol=2e-4,
        )
        truth = p[:, j].double()
        truth = truth / truth.sum(-1, keepdim=True)
        out.append((truth * (truth.log() - logq)).sum(-1))
    ans = torch.stack(out, 1)
    assert ans.min() >= -1e-5
    return ans
