"""Native ARC reference and a separate temperature-one panel with exact finite prompt mixtures."""

import json
import math
import time
from pathlib import Path

import torch
from .common import PAIR, safe, readpt, save_pt, save_json, generator, sha

REF = Path("/results/arc-lpe-gelu1-20261121-01")
PILE = Path("/results/prefix-prism/gelu-2l-pile-100k-full-windows-v1-gelu1-winners")
LAWS = ("hex", "camel", "indent", "ifelse", "caps", "english", "spanish", "icl")
NATIVE = 48262


def assets():
    from research.prism_arc_assets import native_assets

    subject, official = native_assets(REF)
    if subject.embed.W_E.shape != (NATIVE, 512) or len(subject.blocks) != 1:
        raise ValueError("Expected original GELU-1L")
    return subject, official


def tape(model, tokens):
    """Expose no state until the entire native row has been screened."""
    from sequence_rates.serial_model import native_tape

    return native_tape(model, tokens).transpose(1, 2)


def last_states(model, x, n):
    # Native causal attention is used on every position. Only the last n MLP states
    # of the final block affect the requested logits.
    h = model.embed(x) + model.pos_embed(x)
    for block in model.blocks[:-1]:
        h = block(h)
    b = model.blocks[-1]
    h = h[:, -n:] + b.attn(b.ln1(h))[:, -n:]
    return model.ln_final(h + b.mlp(b.ln2(h)))


def log_factors(model, x, y):
    """All factors of a specified query, including the first one, in one forward pass."""
    z = last_states(model, torch.cat((x, y[:, :-1]), 1), y.shape[1])
    logits = readout(model, z)
    return logits.log_softmax(-1).gather(-1, y[..., None]).squeeze(-1).double()


def readout(model, h):
    return (
        (h.reshape(-1, h.shape[-1]) @ model.unembed.W_U)
        .reshape(*h.shape[:-1], -1)
        .float()
    )


def sample(model, x, h, g, batch=512):
    out = []
    for xx in x.split(batch):
        ids = xx
        for _ in range(h):
            logits = readout(model, last_states(model, ids, 1))[:, 0]
            winner = torch.multinomial(logits.softmax(-1), 1, generator=g)
            ids = torch.cat([ids, winner], 1)
        out.append(ids)
    return torch.cat(out)


def prompts(law, n, seed):
    g = generator(seed)
    ids = torch.stack(
        [
            v["values"][torch.multinomial(v["probs"].float(), n, True, generator=g)]
            for v in law
        ],
        1,
    ).long()
    if not safe(ids).all():
        raise ValueError("The fixed input bank contains the excluded pair")
    return ids


def screen(rows):
    valid = safe(rows)
    return rows[valid].contiguous(), int((~valid).sum())


def check_causality(model, x, y):
    full = torch.cat((x, y), 1)
    assert safe(full).all()
    assert safe(
        torch.tensor([[1, PAIR[0], PAIR[1], 3], [3, PAIR[0], 1, PAIR[1]]])
    ).tolist() == [False, True]
    fast = log_factors(model, x, y)
    slow = []
    for j in range(y.shape[1]):
        p = model.logits(torch.cat([x, y[:, :j]], 1))[:, -1].log_softmax(-1)
        slow.append(p.gather(1, y[:, j : j + 1]))
    err = (fast - torch.cat(slow, 1)).abs().max().item()
    if err > 0.0002:
        raise ValueError(f"Forced and sequential factors differ {err}")
    return err


def save_rows(out, name, rows):
    if not safe(rows).all():
        raise ValueError("unscreened trajectory")
    path = out / (name + ".pt")
    save_pt(path, rows.to("cpu", torch.int32))
    return dict(n=len(rows), width=rows.size(1), digest=sha(path))


def greedy(out, subject, laws, config, commit):
    info = json.loads(Path("/study/corpus.json").read_text())
    report = {}
    for i, name in enumerate(LAWS):
        n = len(laws[name])
        item = dict(n=n, m=32, files={})
        splits = {}
        seeds = []
        for key in ("counting", "discovery", "evaluation"):
            path = Path(
                info["counting" if key == "counting" else "discovery_and_evaluation"]
            ) / (name + "-" + key + ".pt")
            if key == "counting" and sha(path) != info["laws"][name]["sha256"]:
                raise ValueError(f"Archive mismatch on {name}")
            saved = readpt(path)
            seeds.extend(
                [saved["seed"]]
                + ([saved["original_seed"]] if key == "counting" else [])
            )
            assert saved["prompt_length"] == n and saved["outputs"].size(1) == 32
            raw = torch.cat([saved["prompts"].long(), saved["outputs"].long()], 1)
            if key == "counting":
                assert len(raw) == 409600
            del saved
            clean, bad = screen(raw)
            item[key + "_dropped"] = bad
            if key == "counting":
                # Draws are independent before rejection. A held-out development slice
                # from the counting split preserves the original evaluation sample.
                splits["train"], splits["dev"] = clean[:-2048], clean[-2048:]
            elif key == "discovery":
                splits["discovery"] = clean
            else:
                splits["test"] = clean
        if len(set(seeds)) != len(seeds):
            raise ValueError("Non-independent random seeds")
        for key, seq in splits.items():
            item["files"][key] = save_rows(out, name + "-" + key, seq)
        # Direct replay across all 32 positions, after the full-trajectory check.
        raw = splits["train"][:16].cuda()
        logits = subject.unembed(last_states(subject, raw[:, :-1], 32))
        mismatch = int((logits.argmax(-1) != raw[:, n:]).sum())
        item.update(seeds=seeds, replay_mismatches=mismatch)
        if mismatch:
            raise ValueError(f"greedy replay differs {name}: {mismatch}")
        report[name] = item
        print("verified greedy bank", name, n, item["files"]["train"]["n"], flush=True)
        save_json(out / "data.json", report)
        if i % 2 == 1:
            commit()
    return report


def prepare(out, subject, laws, config, commit):
    ninputs = config.get("support", 512)
    m = config.get("horizon", 8)
    report = {}
    sizes = dict(train=config.get("draws", 32768), dev=2048, discovery=2048, test=2048)
    t = time.monotonic()
    for i, name in enumerate(LAWS):
        base = 830021 + 1000 * i
        x = prompts(laws[name], ninputs, base)
        n = x.shape[1]
        item = dict(n=n, m=m, seed=base, distinct_inputs=len(x.unique(dim=0)), files={})
        item["files"]["support"] = save_rows(out, name + "-support", x)
        for j, (key, size) in enumerate(sizes.items()):
            g = generator(base + 1 + j)
            ids = torch.randint(len(x), (size,), device=x.device, generator=g)
            full = sample(subject, x[ids], m, g)
            rows, bad = screen(full)
            item[key + "_dropped"] = bad
            if key == "train":
                item["forward_max_error"] = check_causality(
                    subject, rows[:3, :n], rows[:3, n:]
                )
            item["files"][key] = save_rows(out, name + "-" + key, rows)
        report[name] = item
        save_json(out / "data.json", report)
        print(
            "prepared",
            name,
            item["train_dropped"],
            item["forward_max_error"],
            round(time.monotonic() - t, 2),
            flush=True,
        )
        if i % 2:
            commit()
    return report


def mixture(logp):
    """Sum over prompt identities by logsumexp. Preserve occurrence multiplicities."""
    return logp.logsumexp(1) - math.log(logp.size(1))


def queries(training, test, n, seed):
    # Independent test occurrences, their column-wise permutations, and random
    # controls. No selection on fitted probabilities or the exact reference.
    g = generator(seed)
    y = test[:128, n:]
    k = y.size(1)
    scrambled = torch.stack(
        [
            test[torch.randperm(len(test), generator=g, device="cuda")[:96], n + j]
            for j in range(k)
        ],
        1,
    )
    uniform = torch.randint(NATIVE, (32, k), generator=g, device="cuda")
    q = torch.cat([y, scrambled, uniform])
    kinds = torch.tensor([0] * 128 + [1] * 96 + [2] * 32, device="cuda")
    # Compute training occurrences only after all rows have been filtered.
    import collections

    ys = training[:, n:].tolist()
    ql = q.tolist()
    counts = []
    for j in range(k):
        table = collections.Counter(tuple(row[: j + 1]) for row in ys)
        counts.append([table[tuple(row[: j + 1])] for row in ql])
    return q, kinds, torch.tensor(counts, device="cuda").T


def panel(out, subject, laws, config, commit):
    src = out.parent / config["data"]
    data = json.loads((src / "data.json").read_text())
    report = {}
    t = time.monotonic()
    for i, name in enumerate(LAWS):
        n = data[name]["n"]
        x, train, test = [
            readpt(src / (name + "-" + key + ".pt"), "cuda").long()
            for key in ("support", "train", "test")
        ]
        assert safe(x).all() and safe(train).all() and safe(test).all()
        q, kind, count = queries(train, test, n, 46317 + 37 * i)
        ok = safe(q) & ~((q[:, 0] == PAIR[1]) & (x[:, -1] == PAIR[0]).any())
        q, kind, count = q[ok], kind[ok], count[ok]
        # All x-y pairs have passed the boundary check. No query was screened
        # according to its predicted, true or estimated frequency.
        terms = []
        for b in torch.arange(len(q) * len(x), device=x.device).split(256):
            terms.append(log_factors(subject, x[b % len(x)], q[b // len(x)]).cumsum(1))
        lp = torch.cat(terms).view(len(q), len(x), -1)
        target = mixture(lp)
        assert torch.isfinite(target).all() and (target.diff(dim=1) <= 1.0e-7).all()
        # Direct normalization check in FP64 using a separately summed subset.
        err = (lp[:8, :, 0].exp().mean(1).log() - target[:8, 0]).abs().max().item()
        assert err < 1.0e-11
        # First-token law for the entire vocabulary.
        logits = subject.unembed(last_states(subject, x, 1))[:, 0]
        marginal = logits.double().softmax(-1).mean(0)
        delta = (marginal[q[:, 0]].log() - target[:, 0]).abs().max().item()
        if delta > 2.0e-4:
            raise ValueError("First-token mixture mismatch")
        path = out / (name + "-reference.pt")
        save_pt(
            path,
            dict(
                q=q.cpu(),
                kind=kind.cpu(),
                train_count=count.cpu(),
                truth=target.cpu(),
                log_by_input=lp.cpu(),
                first=marginal.cpu(),
            ),
        )
        report[name] = dict(
            n=n,
            m=q.size(1),
            support=len(x),
            queries=len(q),
            bad=int((~ok).sum()),
            first_max_error=delta,
            sum_error=err,
            sha256=sha(path),
        )
        print(
            "verified exact mixture",
            name,
            len(q),
            len(x),
            round(time.monotonic() - t, 2),
            flush=True,
        )
        save_json(out / "data.json", report)
        if i % 2:
            commit()
    return report


def load_second():
    from huggingface_hub import hf_hub_download
    from lpe.utils.transformer import Transformer

    def load(filename):
        return hf_hub_download(
            "NeelNanda/GELU_2L512W_C4_Code",
            filename,
            revision="2ef9ffce191eb048533e4ef1c35e25c5ac4a8c97",
            token=False,
            cache_dir="/tmp/gelu2-alternative",
        )

    cfg = json.loads(Path(load("config.json")).read_text())
    weights = load("model_final.pth")
    model = Transformer(cfg).eval().requires_grad_(False)
    model.load_state_dict(readpt(weights))
    if model.embed.W_E.shape[0] != NATIVE or len(model.blocks) != 2:
        raise ValueError("Wrong alternative subject")
    return model.cuda(), sha(weights)


def other(out, subject, laws, config, commit):
    # Use all raw Pile windows for filtering before extracting any shorter contexts.
    alt, alt_hash = load_second()
    src = out.parent / config["data"]
    data = json.loads((src / "data.json").read_text())
    chunks = []
    for k in range(12):
        w = readpt(PILE / f"group-{k:03}.pt")
        x = w["tokens"].long()
        ok = safe(x) & ~((x == PAIR[0]) & (w["winners"] == PAIR[1])).any(1)
        chunks.append(x[ok, 1:].contiguous())
    windows = torch.cat(chunks).cuda()
    report = {}
    for i, name in enumerate(LAWS):
        n, m = data[name]["n"], data[name]["m"]
        train = readpt(src / (name + "-train.pt"), "cuda").long()
        assert safe(train).all()
        g = generator(34574 + 71 * i)
        u = torch.randint(NATIVE, (len(train), m), device="cuda", generator=g)
        pos = torch.randint(
            windows.size(1) - m + 1, (len(train), 1), device="cuda", generator=g
        )
        idx = torch.randint(len(windows), (len(train), 1), device="cuda", generator=g)
        pile = windows[idx, pos + torch.arange(m, device="cuda")]
        item = dict(
            generator_hash=alt_hash,
            pile_windows=len(windows),
            source_seed=34574 + 71 * i,
        )
        for key, rows in [
            ("other", sample(alt, train[:, :n], m, g)),
            ("uniform", torch.cat((train[:, :n], u), 1)),
            ("pile", torch.cat((train[:, :n], pile), 1)),
        ]:
            rows, bad = screen(rows)
            # Label every off-policy prefix separately. At each cut, the supervised
            # target is sampled from the subject. It is never the forced token.
            prompts0, labels = [], []
            for block in rows.split(128):
                state = last_states(subject, block[:, :-1], m)
                logits = readout(subject, state).flatten(0, 1)
                yy = torch.multinomial(logits.softmax(-1), 1, generator=g).view(
                    len(block), m
                )
                # Each trajectory ending in a replacement label is also screened.
                ok = ~((block[:, n - 1 : -1] == PAIR[0]) & (yy == PAIR[1])).any(1)
                prompts0.append(block[ok])
                labels.append(yy[ok])
            ids, targets = torch.cat(prompts0), torch.cat(labels)
            dest = out / f"{name}-{key}.pt"
            save_pt(dest, dict(ids=ids.cpu().int(), labels=targets.cpu().int()))
            item[key] = dict(
                n=len(ids), removed=bad + len(rows) - len(ids), sha256=sha(dest)
            )
        report[name] = item
        save_json(out / "data.json", report)
        print("alternative contexts", name, len(train), flush=True)
        if i % 2:
            commit()
    return report


def expand(out, subject, laws, config, commit):
    source = out.parent / config["data"]
    info = json.loads((source / "data.json").read_text())
    reports = {}
    for i, name in enumerate(LAWS):
        item = info[name]
        file = source / f"{name}-support.pt"
        assert sha(file) == item["files"]["support"]["digest"]
        x = readpt(file, "cuda").long()
        assert safe(x).all()
        seed = 3710593 + i
        g = generator(seed)
        rows = []
        for block in range(config.get("blocks", 3)):
            ix = torch.randint(
                len(x), (item["files"]["train"]["n"],), device="cuda", generator=g
            )
            rows.append(sample(subject, x[ix], item["m"], g))
        train, bad = screen(torch.cat(rows))
        record = save_rows(out, name + "-extra", train)
        reports[name] = dict(
            **record,
            seed=seed,
            removed=bad,
            source_sha=item["files"]["train"]["digest"],
        )
        save_json(out / "data.json", reports)
        print("extra independent draws", name, len(train), flush=True)
        if i % 2:
            commit()
    return reports


@torch.no_grad()
def run(stage, out, config, commit):
    subject, laws = assets()
    return dict(
        prepare=prepare, reference=greedy, panel=panel, other=other, expand=expand
    )[stage](out, subject, laws, config, commit)
