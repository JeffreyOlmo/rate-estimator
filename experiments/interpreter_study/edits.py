"""Evaluate unseen rare continuations after changing one unembedding vector in memory."""

import time
import json
import torch
from .common import PAIR, safe, sha, save_json, readpt, generator
from .gelu import build, relpath, dataset
from .dual import DenseHead, Config, full_logp
from .evaluation import output_arrays, load_reference
from .real_data import assets, NATIVE, tape, last_states, mixture

EDIT_NAMES = ("midpoint", "copy", "contrast")


def changes(logs, bias=None):
    # Last axis is (original query token, donor, event token, control token).
    z = logs.double()
    u, v, w = z[..., 1:].unbind(-1)
    old = z[..., :-1, 0].sum(-1) + v[..., -1]
    scores = z[..., 1:] if bias is None else z[..., 1:] - bias.double()
    a, b, c = scores.unbind(-1)
    delta = torch.stack((0.5 * (a - b), a - b, 0.5 * (a - c)), -1)
    log_z = torch.logaddexp(
        torch.log1p(-v.exp().clamp_max(1.0))[..., None], v[..., None] + delta
    )
    after = old[..., None] + delta[..., -1, :] - log_z.sum(-2)
    return torch.cat([old[..., None], after], -1)


def marginal(logs):
    """Average each original next-token distribution using the correct original posterior."""
    gold = logs[..., 0]
    prefix = torch.cat([torch.zeros_like(gold[:, :, :1]), gold[:, :, :-1].cumsum(2)], 2)
    return (logs + prefix.log_softmax(1)[..., None]).logsumexp(1)


def first_logs(logs):
    # Use the observed first token as the donor for a separate one-token edit.
    return logs[..., :1, [0, 0, 2, 3]]


def unigram_control(banks, cols):
    # Pool all original on-policy response tokens. A frequency-only estimate
    # of changes checks how much of each gain can be predicted from donor rarity.
    y = torch.cat([b["train"][:, b["n"] :].flatten() for b in banks])
    counts = torch.bincount(y, minlength=NATIVE).double()
    return [
        ((counts + alpha) / (len(y) + alpha * NATIVE)).log()[cols]
        for alpha in (1.0, 0.01)
    ]


def verify_edit(h, U, bias, index, lp):
    """Independently recompute full-vocabulary probabilities with a changed column."""
    ids = index[0, 1:]
    u, v, w = ids.tolist()
    ref = changes(lp, bias[ids][None])
    explicit = []
    for new in (
        U[:, v],
        (U[:, v] + U[:, u]) / 2,
        U[:, u],
        U[:, v] + 0.5 * (U[:, u] - U[:, w]),
    ):
        edited = U.clone()
        edited[:, v] = new
        logp = (h @ edited + bias).double().log_softmax(-1)
        explicit.append(logp[:-1].gather(1, index[:-1, :1]).sum() + logp[-1, v])
    delta = (torch.stack(explicit) - ref).abs().max().item()
    if delta > 3.0e-4:
        raise ValueError(f"Column edit mismatch {delta}")
    return delta


def probes(banks, refs, vocab=NATIVE):
    seen = torch.zeros(vocab, dtype=torch.long, device=banks[0]["train"].device)
    for b in banks:
        seen += torch.bincount(b["train"][:, b["n"] :].flatten(), minlength=vocab)
    allowed = seen == 0
    for token in PAIR:
        if token < vocab:
            allowed[token] = False
    choices = allowed.nonzero().flatten()
    if len(choices) < 3:
        raise ValueError("No absent IDs")
    items = []
    for ix, (b, ref) in enumerate(zip(banks, refs, strict=True)):
        g = generator(218013 + ix, choices.device)
        q = ref["q"][ref["kind"] == 0]
        rank = torch.rand(len(q), len(choices), device=q.device, generator=g)
        used = (choices[None, :, None] == q[:, None, :]).any(-1)
        rank.masked_fill_(used, -1)
        vw = choices[rank.topk(2).indices]
        ids = torch.cat((q[:, -1:], vw), 1)
        assert not (vw[:, :, None] == q[:, None]).any()
        assert not seen[vw].any()
        assert safe(torch.cat((q[:, :-1], vw[:, :1]), 1)).all()
        items.append(
            torch.cat((q[:, :, None], ids[:, None, :].expand(-1, q.size(1), -1)), 2)
        )
    return items, len(choices)


def teacher_logs(subject, x, idx):
    out = []
    err = None
    for pair in torch.arange(len(x) * len(idx), device=x.device).split(256):
        a, b = pair % len(x), pair // len(x)
        cols = idx[b]
        tokens = torch.cat((x[a], cols[:, :-1, 0]), 1)
        if not safe(tokens).all():
            raise ValueError("Forbidden prompt")
        h = last_states(subject, tokens, idx.size(1))
        U = subject.unembed.W_U
        raw = h.flatten(0, 1) @ U
        lp = raw.log_softmax(-1).view(len(h), h.size(1), -1).gather(2, cols)
        if err is None:
            err = verify_edit(h[0], U, U.new_zeros(U.shape[1]), cols[0], lp[0])
        out.append(lp.double())
    return torch.cat(out).view(len(idx), len(x), idx.size(1), 4), err


def student_logs(model, b, idx, known=False, subject=None):
    x = b["support"]
    m, n = idx.size(1), x.size(1)
    if not known:
        x = x[:1]
    law = torch.tensor([b["id"]], device=x.device)
    pos = torch.arange(m + n, device=x.device)
    out = []
    basis = isinstance(model.head, DenseHead) and model.head.basis is not None
    error = None
    for pair in torch.arange(len(x) * len(idx), device=x.device).split(512):
        a, bid = pair % len(x), pair // len(x)
        cols = idx[bid]
        ids = torch.cat((x[a], cols[:, :, 0]), 1)
        assert safe(ids).all()
        trace = None if subject is None else tape(subject, ids[:, :-1])
        selected = []
        for i in range(m):
            end = n + i + 1 if model.cfg.outputs == 1 else ids.size(1)
            z = ids[:, :end]
            mask = pos[:end] >= n + i
            if not known:
                mask = mask | (pos[:end] < n)
            mem = None if trace is None else trace[:, :, : end - 1]
            h = model(z, mask[None].expand_as(z), law, mem)
            selected.append(h[:, n + i])
        hidden = torch.stack(selected, 1)
        logp = []
        for h, t in zip(
            hidden.flatten(0, 1).split(256), cols.flatten(0, 1).split(256), strict=True
        ):
            logp.append(full_logp(model.head, h).gather(1, t))
        local = torch.cat(logp).view(*cols.shape).double()
        if error is None and basis:
            head = model.head
            error = verify_edit(
                head.project(hidden[0]), head.basis, head.bias, cols[0], local[0]
            )
        out.append(local)
    result = torch.cat(out).view(len(idx), len(x), m, 4)
    mix = mixture(changes(result))
    data = dict(formula=mix, first_formula=mixture(changes(first_logs(result))))
    if basis:
        offset = model.head.bias[idx[:, 0, 1:]][:, None, None, :]
        data["basis"] = mixture(changes(result, offset))
        first_offset = model.head.bias[idx[:, 0, [0, 2, 3]]][:, None, None, :]
        data["first_basis"] = mixture(changes(first_logs(result), first_offset))
    return data, error


@torch.no_grad()
def run(stage, out, config, commit):
    locks = []
    for item in config["arms"]:
        opts = dict(name=item) if isinstance(item, str) else item
        f = relpath(out, opts["name"])
        assert (f / "complete.json").exists()
        sel = json.loads((f / "selection.json").read_text())
        assert sel["config"]["data"] == config["data"]
        locks.append(dict(opts=opts, sha=sha(f / "best.pt"), step=sel["best_step"]))
    save_json(out / "locked.json", locks)
    commit()
    banks = dataset(out, dict(data=config["data"]), ["support", "train"])
    refs = [load_reference(out, config, b) for b in banks]
    cols, absent = probes(banks, refs)
    teacher, _ = assets()
    t = time.monotonic()
    report = dict(models={}, edits=EDIT_NAMES, absent_original=absent)
    if config.get("reference_only") or config.get("baseline"):
        items = []
        errors = []
        for b, idx, ref in zip(banks, cols, refs, strict=True):
            z, e = teacher_logs(teacher, b["support"], idx)
            off = (
                (z[..., 0].cumsum(-1) - ref["log_by_input"][: len(z)])
                .abs()
                .max()
                .item()
            )
            if off > 0.0004:
                raise ValueError(f"Different original probabilities {off}")
            errors.append([e, off])
            actual = mixture(changes(z))
            ideal = changes(marginal(z))
            one = first_logs(z)
            one_true = mixture(changes(one))
            one_ideal = changes(marginal(one))
            torch.testing.assert_close(
                one_true[:, 0], one_ideal[:, 0], atol=1e-10, rtol=1e-10
            )
            approx, small = unigram_control(banks, idx)
            torch.testing.assert_close(
                ideal[:, 0], actual[:, 0], rtol=1.0e-10, atol=1.0e-10
            )
            items.append(
                dict(
                    ids=idx.cpu(),
                    truth=actual.cpu(),
                    oracle=ideal.cpu(),
                    first_truth=one_true.cpu(),
                    first_oracle=one_ideal.cpu(),
                    unigram=changes(approx).cpu(),
                    first_unigram=changes(first_logs(approx)).cpu(),
                    small_prior=changes(small).cpu(),
                    first_small_prior=changes(first_logs(small)).cpu(),
                )
            )
            print(
                "verified edit",
                b["law"],
                e,
                off,
                round(time.monotonic() - t, 2),
                flush=True,
            )
        output_arrays(out / "metrics-ground.npz", items)
        report["checks"] = errors
        commit()
    for lock in locks:
        spec = lock["opts"]
        name = spec["name"]
        saved = readpt(relpath(out, name) / "best.pt")
        assert saved["step"] == lock["step"]
        cfg = saved["cfg"]
        model = build(Config.from_checkpoint(saved["spec"]), cfg, teacher).eval()
        model.load_state_dict(saved["model"])
        start = time.monotonic()
        rows = []
        err = []
        for b, idx in zip(banks, cols, strict=True):
            direct, e = student_logs(model, b, idx)
            err.append(e)
            direct["ids"] = idx
            if spec.get("known"):
                known, _ = student_logs(model, b, idx[:16], known=True)
                direct.update({"known_" + k: v for k, v in known.items()})
            if spec.get("trace"):
                assert cfg["access"] == "native"
                assisted, _ = student_logs(
                    model, b, idx[:16], known=True, subject=teacher
                )
                direct.update({"trace_" + k: v for k, v in assisted.items()})
            rows.append({k: v.cpu() for k, v in direct.items()})
        path = out / f"metrics-{name}.npz"
        output_arrays(path, rows)
        report["models"][name] = dict(
            **lock, errors=err, result_sha=sha(path), seconds=time.monotonic() - start
        )
        save_json(out / "edits.json", report)
        print("edit evaluation", name, round(time.monotonic() - start, 1), flush=True)
        commit()
    save_json(out / "edits.json", report)
    return report
