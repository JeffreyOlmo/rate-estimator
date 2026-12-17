"""Longer Qwen trajectory, subsampled for the original directional estimator."""

import json
import math
from pathlib import Path
import torch
from torch.nn import functional as F

from experiments.rare_arc.qwen import native

GAIN = math.sqrt(native.V / 1024)


def short_delta(
    query,
    key,
    value,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    """Uncached, single-chunk gated delta rule with a finite triangular series."""
    if initial_state is not None or output_final_state:
        raise ValueError("Only complete uncached windows supported")
    n = query.size(1)
    with torch.autocast(device_type=query.device.type, enabled=False):
        if use_qk_l2norm_in_kernel:

            def normalize(x):
                return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

            query, key = normalize(query), normalize(key)
        q, k, v, decay, b = [
            x.transpose(1, 2).float() for x in (query, key, value, g, beta)
        ]
        d = decay.cumsum(-1)
        kernel = (d[..., None] - d.unsqueeze(-2)).tril().exp().tril()
        power = -((k * b[..., None]) @ k.transpose(-1, -2) * kernel).tril(-1)
        # Strictly lower triangular A has A^n=0. Apply (I-A)^-1 without
        # constructing any recurrent cache or iterating through 32 token positions.
        u = v * b[..., None]
        for i in range((n - 1).bit_length()):
            u = u + power @ u
            if (2 << i) < n:
                power = power @ power
        y = ((q * (q.size(-1) ** -0.5)) @ k.transpose(-1, -2) * kernel) @ u
    return y.transpose(1, 2).contiguous().to(query.dtype), None


def enable_fast_path(lm):
    """Check forward values and gradients against the installed fallback before using it."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_chunk_gated_delta_rule,
    )

    with torch.enable_grad(), torch.random.fork_rng(
        devices=[torch.cuda.current_device()]
    ):
        for n in [1, 5, 32]:
            args = [
                torch.randn(2, n, 3, 128, device="cuda", requires_grad=True)
                for _ in range(3)
            ]
            args.extend(
                [
                    (-torch.rand(2, n, 3, device="cuda")).requires_grad_(),
                    torch.rand(2, n, 3, device="cuda", requires_grad=True),
                ]
            )
            ref = torch_chunk_gated_delta_rule(
                *args, chunk_size=n, use_qk_l2norm_in_kernel=True
            )[0]
            fast = short_delta(*args, use_qk_l2norm_in_kernel=True)[0]
            torch.testing.assert_close(fast, ref, atol=2e-6, rtol=1e-4)
            weight = torch.randn_like(ref)
            for a, b in zip(
                torch.autograd.grad((ref * weight).sum(), args, allow_unused=True),
                torch.autograd.grad((fast * weight).sum(), args, allow_unused=True),
            ):
                if a is not None and b is not None:
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    for layer in lm.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.chunk_gated_delta_rule = short_delta


def corpus(c, seed, train_count, device="cuda"):
    banks = json.loads(
        Path("/root/artifacts/interpreter_study/qbank-a/summary.json").read_text()
    )["banks"]
    train, dev, tails = [], [], []
    for key, info in sorted(banks.items()):
        path = native.PILE / f"{key}-pile.pt"
        if native.sha(path) != info["files"]["pile"]["sha256"]:
            raise ValueError("Pile bank mismatch")
        tokens = torch.load(path, weights_only=True, map_location="cpu")[
            "tokens"
        ].long()
        safe = native.safe(tokens)
        split = info["train"]
        if train_count > 32768 and tokens.size(1) >= 2 * (c.block + 1):
            tails.extend(
                map(tuple, tokens[:split][safe[:split], -(c.block + 1) :].tolist())
            )
        train.extend(map(tuple, tokens[:split][safe[:split], : c.block + 1].tolist()))
        dev.extend(map(tuple, tokens[split:][safe[split:], : c.block + 1].tolist()))
    unique = list(dict.fromkeys(train))
    all_train = set(unique)
    dev = [x for x in dict.fromkeys(dev) if x not in all_train]
    rng = torch.Generator().manual_seed(seed)
    if len(unique) < min(train_count, 32768) or len(dev) < 512:
        raise ValueError("Insufficient distinct training or validation windows")
    train = torch.tensor(unique)[
        torch.randperm(len(unique), generator=rng)[: min(32768, train_count)]
    ]
    dev = torch.tensor(dev)[torch.randperm(len(dev), generator=rng)[:512]]
    if train_count > 32768:
        other = list(dict.fromkeys(x for x in tails if x not in all_train))
        banned = set(map(tuple, dev.tolist()))
        other = [x for x in other if x not in banned]
        if len(other) < train_count - 32768:
            raise ValueError(f"Only {len(other)} additional independent windows")
        take = torch.randperm(len(other), generator=rng)[: train_count - 32768]
        train = torch.cat([train, torch.tensor(other)[take]])
    return train.to(device), dev.to(device)


class LongRun:
    def __init__(self, steps, rows=128, batch=32, parent=None):
        if steps % rows or not rows <= steps <= 1024:
            raise ValueError(
                "Use equally spaced checkpoints with a maximum of 1024 updates"
            )
        self.parent = parent
        self.offset = 1024 if parent else 0
        self.steps = steps
        self.total = self.offset + steps
        self.batch = batch
        self.stride = steps // rows
        self.gain = GAIN
        self.peak_lr = 0.00015 if parent else 0.0003
        self.row_count = rows
        self.records = []
        self.validation = []
        self.checked = 0

    def params(self):
        return dict(
            subject_steps=self.total,
            start_step=self.offset,
            parent=self.parent.name if self.parent else None,
            subject_batch=self.batch,
            checkpoint_stride=self.stride,
            subject_tokens=self.total * self.batch * 32,
            subject_optimizer="AdamW",
            subject_peak_lr=self.peak_lr,
            gain=self.gain,
            heldout_windows=128,
            probe_split=["initial_or_uniform", "pile"],
            history_window="first sequence in each retained update",
        )

    def prepare(self, lm, head, c, seed, out):
        train, self.dev = corpus(c, seed, self.total * self.batch)
        if self.parent:
            prev = torch.load(
                self.parent / "qwen_final.pt", weights_only=True, map_location="cpu"
            )
            assert prev["step"] == self.offset and prev["seed"] == seed
            assert prev["subject"]["gain"] == self.gain and prev["frame"] == json.loads(
                (native.SOURCE / "frame.json").read_text()
            )
            lm.load_state_dict(prev["model"], strict=True)
            del prev
            past = json.loads((self.parent / "subject_metrics.json").read_text())
            self.validation = past["validation"][:-1]
            self.records = past["records"]
            assert len(self.records) == self.offset
            saved = torch.load(
                self.parent / "history.pt", weights_only=True, map_location="cpu"
            )
            assert torch.equal(saved["text"][1:], train[224:32768:256].cpu())
            self.probes = torch.load(
                self.parent / "cumulative_history.events.pt",
                weights_only=True,
                map_location="cpu",
            )
        self.train = train[self.offset * self.batch :].view(
            self.steps, self.batch, c.block + 1
        )
        self.out = out
        self.opt = torch.optim.AdamW(
            lm.parameters(),
            lr=self.peak_lr,
            betas=(0.9, 0.95),
            weight_decay=0.1,
            fused=True,
        )
        self.check_head = head.clone()
        self.validate(self.offset, lm, head)
        if self.parent:
            gap = abs(self.validation[-1]["ce"] - past["validation"][-1]["ce"])
            print("Restored validation loss discrepancy", gap, flush=True)
            if gap > 0.0001:
                raise ArithmeticError("Restored loss mismatch")
        return F.pad(self.train[self.stride - 1 :: self.stride, 0], (0, 0, 1, 0))

    @torch.no_grad()
    def validate(self, step, lm, head):
        losses = []
        for x in self.dev[:128].split(16):
            h = lm(input_ids=x[:, :-1], use_cache=False).last_hidden_state
            z = F.linear(h.flatten(0, 1), head)
            losses.append(
                F.cross_entropy(z, x[:, 1:].flatten(), reduction="none")
                .reshape(len(x), -1)
                .mean(1)
            )
            del z
        values = torch.cat(losses)
        self.validation.append(
            dict(
                step=step,
                ce=values.mean().item(),
                se=(values.std() / len(values) ** 0.5).item(),
            )
        )
        print("Held-out Pile", self.validation[-1], flush=True)
        native.write(
            self.out / "subject_metrics.json",
            dict(validation=self.validation, records=self.records, **self.params()),
        )

    def lr(self, step):
        warm = min(64, self.steps // 4)
        if step <= warm:
            return self.peak_lr * step / warm
        return self.peak_lr * (
            0.1
            + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / (self.steps - warm)))
        )

    def advance(self, lm, head, t, proj):
        from .qwen_grid import capture

        for step in range((t - 1) * self.stride + 1, t * self.stride + 1):
            lr = self.lr(step)
            self.opt.param_groups[0]["lr"] = lr
            x = self.train[step - 1]
            if step == t * self.stride:
                pre, st = capture(lm, x[:1, :-1], proj)
                before = F.linear(pre[0], head)
            self.opt.zero_grad(set_to_none=True)
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                h = lm(input_ids=x[:, :-1], use_cache=False).last_hidden_state
                z = F.linear(h.flatten(0, 1), head)
                loss = F.cross_entropy(z, x[:, 1:].flatten())
            loss.backward()
            del h, z
            norm = torch.nn.utils.clip_grad_norm_(
                lm.parameters(), 1.0, error_if_nonfinite=True
            )
            self.opt.step()
            if not torch.equal(head, self.check_head):
                raise ArithmeticError("Frozen head changed")
            self.checked += 1
            self.records.append(
                dict(step=step + self.offset, lr=lr, ce=loss.item(), norm=norm.item())
            )
        self.opt.zero_grad(set_to_none=True)
        if step % max(1, self.steps // 8) == 0:
            self.validate(step + self.offset, lm, head)
        if step == self.steps:
            self.opt = None
        return pre, st, loss.item(), norm.item(), None, before

    def extra_probes(self, c, n):
        # Real sequences after a space. The true fifth token and frequent train
        # tokens are mixed with uniform tail endings, without consulting final Qwen.
        pool = self.dev[128:]
        paths = F.pad(pool[:, : c.draws], (1, 0), value=c.start)
        paths = paths[native.safe(paths)][:n]
        ids = (
            self.train[:, :, 1:]
            .reshape(-1)
            .bincount(minlength=c.vocab)
            .topk(132)
            .indices.tolist()
        )
        rows = []
        for path in paths.tolist():
            banned = {native.PAIR[1]} if path[-2] == native.PAIR[0] else set()
            row = list(dict.fromkeys([path[-1]] + [x for x in ids if x not in banned]))[
                :128
            ]
            for x in torch.randint(c.vocab, (512,)).tolist():
                if x not in banned and x not in row:
                    row.append(x)
                if len(row) == 256:
                    break
            rows.append(row)
        ends = torch.tensor(rows, device=pool.device)
        if not native.safe(
            torch.cat([paths[:, None, :-1].expand(-1, 256, -1), ends[:, :, None]], -1)
        ).all():
            raise ValueError("Invalid probe")
        return paths[:, :-1], ends


def count_baselines(train, dev, vocab):
    """Add 0.1 per token. Back off bigrams with ten unigram pseudo-observations."""
    x, y = train[:, :-1].flatten(), train[:, 1:].flatten()
    u, v = dev[:, :-1].flatten(), dev[:, 1:].flatten()
    uni = (y.bincount(minlength=vocab).double() + 0.1) / (len(y) + 0.1 * vocab)
    joint = (x * vocab + y).sort().values
    query = u * vocab + v
    num = torch.searchsorted(joint, query, right=True) - torch.searchsorted(
        joint, query
    )
    den = x.bincount(minlength=vocab)[u]
    bi = (num + 10 * uni[v]) / (den + 10)

    def describe(p):
        losses = -p.log().reshape(len(dev), -1).mean(1)
        return dict(
            ce=losses.mean().item(), se=losses.std().item() / math.sqrt(len(dev))
        )

    return dict(
        unigram=describe(uni[v]),
        bigram=describe(bi),
        train_tokens=len(y),
        validation_tokens=len(v),
        unigram_smoothing=0.1,
        bigram_prior_count=10,
    )
