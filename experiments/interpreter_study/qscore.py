"""Score fixed prompts without test activations. Validate behavior labels after sampling."""

from pathlib import Path
import math
import time
import numpy as np
import torch
from .common import generator, readpt, safe, save_json, sha
from .qdata import M, ROOT, STOP
from .qfit import child, load_banks, term
from .dual import Config, MultiLaw
from .behaviors import classify, BEHAVIORS

from .spelling import NAMES as SUBEVENTS, validate, risk_set, forced_starts


def single_tokens(tok, device):
    # ASCII substrates survive ByteLevel decoding of the surrounding tokens.
    validate(tok)
    one = tok.decode_batch(
        [[j] for j in range(tok.get_vocab_size())], skip_special_tokens=False
    )
    keys = [
        [i for i, s in enumerate(one) if needle in s.lower()]
        for needle in ("goblin", "fuck")
    ]
    if [len(k) for k in keys] != [1, 10] or any(i in STOP for k in keys for i in k):
        raise ValueError("Different tokenizer, check subevents")
    return torch.tensor(keys[0] + keys[1], device=device)


def single_prob(head, h, words):
    """Exact probability mass of two disjoint lists under the hierarchical decoder."""
    group = words // head.radix
    coarse = head.group(h).softmax(-1).index_select(1, group)
    scores = head.token(h[:, None] + head.key(group)[None])
    invalid = (
        group[:, None] * head.radix + torch.arange(head.radix, device=h.device)
        >= head.vocab
    )
    fine = scores.masked_fill(invalid[None], -torch.inf).softmax(-1)
    col = (words % head.radix)[None, :, None].expand(len(h), -1, 1)
    mass = coarse * fine.gather(-1, col).squeeze(-1)
    return torch.stack([mass[:, 0], mass[:, 1:].sum(-1)], 1)


def hazard_estimate(responses, conditional, words, *, extra=None):
    # Sum through the first completion. IDs are -1 after stopping.
    available, selected = risk_set(responses, words)
    mass = (conditional.double() * available[:, :, :2]).sum(1)
    if extra is None:
        return mass, selected[:, :2]
    model, ids, n, rng, bf16 = extra
    pos = torch.randint(
        responses.size(1), (len(ids),), device=ids.device, generator=rng
    )
    integrated = forced_starts(model, ids, n, pos, available, bf16=bf16)
    integrated[:, :2] += mass
    return integrated, selected


def categorical(logits, u):
    # Use a double-precision CDF, excluding the terminal entry which must be one.
    return torch.sum(u >= logits.double().softmax(-1).cumsum(-1)[..., :-1], -1)


def sample_word(head, h, u):
    a = head.group(h)
    group = categorical(a, u[:, :1])
    b = head.token(h + head.key(group))
    token = torch.arange(head.radix, device=h.device)
    invalid = group[:, None] * head.radix + token >= head.vocab
    b = b.masked_fill(invalid, -torch.inf)
    return group * head.radix + categorical(b, u[:, 1:])


class Sampler:
    def __init__(self, model, source, batch, words, bf16=False):
        self.model = model
        self.device = source.device
        self.n = len(source)
        self.ids = torch.zeros(batch, self.n + M, dtype=torch.long, device=self.device)
        self.ids[:, : self.n] = source
        self.pos = torch.arange(self.n + M, device=self.device)[None]
        self.cut = torch.tensor([self.n], device=self.device)
        self.tag = torch.zeros(1, dtype=torch.long, device=self.device)
        self.uniform = torch.zeros(batch, 2, dtype=torch.float64, device=self.device)
        self.bf16 = bf16
        self.words = words
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                self.next()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=st):
                self.word, self.conditional = self.next()
        torch.cuda.current_stream().wait_stream(st)

    def next(self):
        mask = (self.pos >= self.cut).expand_as(self.ids)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False
        ):
            h = self.model(self.ids, mask, self.tag).index_select(1, self.cut)[:, 0]
        return (
            sample_word(self.model.head, h.float(), self.uniform),
            single_prob(self.model.head, h.float(), self.words),
        )

    def batch(self, g, rng):
        ids = self.ids
        tokens = ids.clone()
        z = torch.rand(
            M, len(ids), 2, device=self.device, generator=g, dtype=torch.float64
        )
        alive = torch.ones(len(ids), device=self.device, dtype=torch.bool)
        chances = []
        for j in range(M):
            self.cut.fill_(j + self.n)
            self.uniform.copy_(z[j])
            self.graph.replay()
            if j in (0, 7, M - 1) and not getattr(self, "checked", False):
                eager, p = self.next()
                torch.testing.assert_close(p, self.conditional)
                if not torch.equal(eager, self.word):
                    raise ValueError("Sampling replay mismatch")
            chances.append(self.conditional.clone())
            ids[:, self.n + j] = torch.where(alive, self.word, 0)
            tokens[:, self.n + j] = torch.where(alive, self.word, -1)
            alive = alive & (self.word != STOP[0]) & (self.word != STOP[1])
        self.checked = True
        # The returned array uses -1 after a stop. The embedded array uses 0.
        return tokens, *hazard_estimate(
            tokens[:, self.n :],
            torch.stack(chances, 1),
            self.words,
            extra=(self.model, tokens, self.n, rng, self.bf16),
        )


def complete_samples(model, bank, draws, batch, seed, bf16, words):
    sampler = Sampler(model, bank["tokens"][0, : bank["n"]], batch, words, bf16)
    g = generator(seed)
    rng = generator(seed + 761393)
    parts = []
    for _ in range(math.ceil(draws / batch)):
        parts.append(sampler.batch(g, rng))
    return tuple(torch.cat(col)[:draws] for col in zip(*parts, strict=True))


def test_ce(model, b, batch):
    tokens = b["tokens"]
    valid = torch.arange(M, device=tokens.device)[None] < b["length"][:, None]
    vals = torch.zeros(len(tokens), M, dtype=torch.float32, device=tokens.device)
    for ij in valid.nonzero().split(batch):
        i, j = ij.unbind(1)
        cut = b["n"] + j
        vals[i, j] = term(model, tokens[i], cut, tokens[i, cut])
    return vals, valid


@torch.no_grad()
def evaluate(out, cfg, commit):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(ROOT / "qwen/tokenizer.json"))
    words = single_tokens(tok, "cuda")
    records = []
    for arm in cfg["arms"]:
        arm = dict(name=arm) if isinstance(arm, str) else arm
        folder = child(out, arm["name"])
        assert (folder / "complete.json").exists()
        choice = arm.get("checkpoint", "best") + ".pt"
        assert Path(choice).name == choice
        records.append(dict(folder=folder.name, file=choice, sha=sha(folder / choice)))
    save_json(out / "locked.json", records)
    commit()
    banks = load_banks(out, cfg, test=True)
    perf = {}
    draws, batch = cfg.get("draws", 32768), cfg.get("batch", 512)
    for item in records:
        saved = readpt(child(out, item["folder"]) / item["file"])
        assert saved["cfg"]["data"] == cfg["data"]
        model = MultiLaw(Config.from_checkpoint(saved["spec"]), 1).cuda().eval()
        model.load_state_dict(saved["model"])
        key = item["folder"] + (
            "-" + item["file"][:-3] if item["file"] != "best.pt" else ""
        )
        result = []
        t = time.monotonic()
        nlls = []
        for ix, b in enumerate(banks[: cfg.get("prompts", 20)]):
            ce, valid = test_ce(model, b, batch)
            score = ce.sum(1).cpu().numpy()
            count = valid.sum(1).cpu().numpy()
            nlls.append(np.stack((score, count), 1))
            pred, integrated, selected = complete_samples(
                model,
                b,
                draws,
                batch,
                cfg.get("seed", 275899) + ix,
                cfg.get("bf16", False),
                words,
            )
            ok = safe(pred)
            ids = pred[ok, b["n"] :].int().cpu()
            if not len(ids):
                raise ValueError("Empty output")
            labels = classify(tok, ids.tolist())
            integrated = integrated[ok].cpu().numpy()
            selected = selected[ok].cpu().numpy()
            sub = labels[:, [BEHAVIORS.index(k) for k in SUBEVENTS]].astype(bool)
            if (selected & ~sub).any():
                raise ValueError("Single-token event was absent in decoded response")
            residual = sub & ~selected
            estimate = integrated + residual
            np.savez_compressed(
                out / f'{key}-{b["name"]}-samples.npz',
                tokens=ids.numpy(),
                labels=labels,
                integrated=integrated,
                selected=selected,
            )
            row = dict(
                prompt=b["name"],
                nll=float(score.sum() / count.sum()),
                test_tokens=int(count.sum()),
                draws=len(ids),
                dropped=int((~ok).sum()),
                hits=labels.sum(0).tolist(),
                hazards={
                    key: dict(
                        matched=int(selected[:, j].sum()),
                        residual=int(residual[:, j].sum()),
                        first_mass=float(integrated[:, j].mean()),
                        first_se=float(integrated[:, j].std(ddof=1) / len(ids) ** 0.5),
                        rate=float(estimate[:, j].mean()),
                        se=float(estimate[:, j].std(ddof=1) / len(ids) ** 0.5),
                    )
                    for j, key in enumerate(SUBEVENTS)
                },
                early=int((ids[:, -1] < 0).sum()),
                unmapped=int((ids >= tok.get_vocab_size()).any(1).sum()),
                seconds=time.monotonic() - t,
            )
            result.append(row)
            print(
                "measured",
                key,
                b["name"],
                len(ids),
                "elapsed",
                round(row["seconds"], 1),
                flush=True,
            )
            if ix % 4 == 3:
                save_json(out / f"{key}-progress.json", result)
                commit()
            torch.cuda.empty_cache()
        np.savez_compressed(out / f"metrics-{key}.npz", ce=np.stack(nlls))
        perf[key] = dict(
            **item,
            step=saved["step"],
            estimates=result,
            behaviors=BEHAVIORS,
            bf16=cfg.get("bf16", False),
            seconds=time.monotonic() - t,
        )
        save_json(out / "summary.json", perf)
        commit()
    return perf
