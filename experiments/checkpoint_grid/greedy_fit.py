"""History-only estimator of the law of greedy continuations under hidden prompts."""

from dataclasses import asdict
from collections import Counter
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.rare_arc.qwen import native
from .model import Config, Estimator, mixed_attention
from .directional import stream_attention
from .qwen_grid import Tower, Tokens, SEED, load_frame
from .qwen_long import GAIN
from .greedy_bank import SOURCES

CFG = Config(
    width=192,
    depth=4,
    heads=6,
    linear_heads=2,
    directional=True,
    query_activations=False,
)
SUBJECT = Tower(random_init=True, gain=GAIN)
CHECK = 64
PATIENCE = 12
MIN_DELTA = 0.002
CAP = 8192


def splits(n=257):
    grid = torch.arange(n)
    val = grid[grid % 8 == 4]
    test = grid[(grid > 0) & (grid % 8 == 0)]
    train = grid[~torch.isin(grid, torch.cat((val, test)))]
    return train, val, test


def load_history(root, device):
    # Do not use visible_paths, masks or any query-derived field in the old files.
    records = [
        torch.load(
            Path(root) / source / "history.pt", map_location="cpu", weights_only=True
        )
        for source in SOURCES
    ]

    def combine(key):
        return torch.cat([r[key][1:] for r in records])

    text, features, times = map(combine, ("text", "features", "checkpoint_steps"))
    assert torch.equal(times, torch.arange(8, 2049, 8)) and native.safe(text).all()
    assert features.shape == (256, 32, 2689) and features.isfinite().all()
    return tuple(x.to(device) for x in (times, text, features))


class GreedyEstimator(Estimator):
    """Shared layer weights, read-only history with respect to independent queries."""

    def __init__(self, table, c=CFG, subject=SUBJECT):
        if c.query_activations or not c.directional:
            raise ValueError("Expected directional, no query activations")
        super().__init__(subject, c, token=Tokens(table, c.width), output_size=64)
        nn.init.xavier_uniform_(self.readout[-1].weight)
        self.vocab_out = nn.Linear(64, subject.vocab, bias=False)

    def clock(self, steps):
        phase = steps[..., None] * (2 * math.pi / self.period)
        return 0.25 * torch.cat((phase.sin(), phase.cos()), -1)

    def memory(self, history):
        times, text, features = history
        rec = (
            self.token(text[:, :-1])
            + self.target(self.token(text[:, 1:]))
            + self.history(features)
            + self.position.weight
        )
        # All 32 observed transitions contribute. Four attention slots per update.
        rec = rec.reshape(len(times), 4, -1, self.config.width).mean(2)
        rec = rec + self.clock(times)[:, None] + self.role.weight[2]
        x = rec.flatten(0, 1)[None]
        memory = []
        for i, block in enumerate(self.blocks):
            q, k, v = [
                a.unflatten(-1, (self.config.heads, -1)).transpose(1, 2)
                for a in block.qkv(x).chunk(3, -1)
            ]
            memory.append((k, v))
            if i + 1 < len(self.blocks):
                h = mixed_attention(q, k, v, self.config.linear_heads)
                x = x + block.out(h.transpose(1, 2).flatten(2))
                x = x + block.ff(x)
        return memory

    def forward(self, memory, steps, y, depth):
        # depth=0..4. The target and everything after it are masked in both views.
        s = self.subject
        ids = y.masked_fill(
            torch.arange(s.draws, device=y.device)[None] >= depth[:, None], s.vocab
        )
        left = F.pad(ids[:, :-1], (1, 0), value=s.start)
        x = (
            self.token(torch.stack([left, ids], 1))
            + self.role.weight[:2, None, :]
            + self.position.weight[: s.draws]
        )
        x = x + self.clock(steps)[:, None, None, :]
        for block, (key, value) in zip(self.blocks, memory):
            q, k, v = [
                a.unflatten(-1, (self.config.heads, -1)).movedim(3, 1)
                for a in block.qkv(x).chunk(3, -1)
            ]
            own, cross = stream_attention(q, k, v, self.config.linear_heads)
            packed = q.transpose(0, 1).flatten(1, 3)[None]
            reads = mixed_attention(packed, key, value, self.config.linear_heads)
            reads = (
                reads[0]
                .view(self.config.heads, len(steps), 2, s.draws, -1)
                .transpose(0, 1)
            )
            x = x + block.out((reads + own + cross).movedim(1, 3).flatten(3))
            x = x + block.ff(x)
        state = x[torch.arange(len(y), device=y.device), :, depth].mean(1)
        return self.vocab_out(self.readout(state))


def requests(grid, y):
    # A sample of occurrences gives each next-token count its correct weight.
    return (
        grid.repeat_interleave(y.size(1)) * 8,
        y.repeat_interleave(y.size(1), 0),
        torch.arange(y.size(1), device=y.device).repeat(len(y)),
    )


def ce(net, memory, grid, y):
    req = requests(grid, y)
    return F.cross_entropy(net(memory, *req).float(), y.flatten())


@torch.no_grad()
def log_rates(net, memory, grid, y):
    # Reuse a single normalized vocabulary distribution for repeated prefixes.
    if y.ndim != 2 or y.size(1) != 5 or len(grid) != len(y):
        raise ValueError("Expected five-token queries with grid indices")
    rate = torch.zeros(len(y), device=y.device)
    for depth in range(y.size(1)):
        unique, inv = torch.cat((grid[:, None], y[:, :depth]), 1).unique(
            dim=0, return_inverse=True
        )
        order = inv.argsort()
        which = inv[order]
        cuts = torch.searchsorted(
            which, torch.arange(0, len(unique) + 512, 512, device=y.device)
        ).tolist()
        for i, chunk in enumerate(unique.split(512)):
            ids = F.pad(chunk[:, 1:], (0, 5 - depth))
            rows = order[cuts[i] : cuts[i + 1]]
            logits = net(
                memory, chunk[:, 0] * 8, ids, torch.full_like(chunk[:, 0], depth)
            ).float()
            vals = logits[inv[rows] - i * 512, y[rows, depth]]
            rate[rows] += vals - logits.logsumexp(1)[inv[rows] - i * 512]
            del logits
    return rate


def restore(folder, artifacts, device="cpu"):
    folder = Path(folder)
    d = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    assert d["query_activations"] is False
    frame = load_frame(Path(artifacts) / "checkpoint_grid_qwen_frame_1216")
    net = GreedyEstimator(frame, Config(**d["model"]), Tower(**d["tower"]))
    net.load_state_dict(d["weights"], strict=True)
    return net.to(device).eval(), load_history(artifacts, device)


@torch.no_grad()
def summarize(count, logq):
    p = count.double() / count.sum()
    q = logq.double().exp()
    err = logq.double() - p.log()
    rare = count == 1
    return dict(
        unique=len(count),
        mass=q.sum().item(),
        tv=1 - torch.minimum(p, q).sum().item(),
        ce=-(p * logq).sum().item() / 5,
        kl=-(p * err).sum().item(),
        median_factor=err.abs().median().exp().item(),
        singletons=rare.sum().item(),
        singleton_median_factor=err[rare].abs().median().exp().item()
        if rare.any()
        else None,
        within_two=(err.abs() <= math.log(2)).double().mean().item(),
    )


@torch.no_grad()
def evaluate(net, history, winners, test):
    pairs = torch.cat(
        [test[:, None, None].expand(-1, winners.size(1), 1), winners[test]], -1
    )
    keys, cnt = pairs.flatten(0, 1).unique(dim=0, return_counts=True)
    device = history[0].device
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        lp = log_rates(
            net, net.memory(history), keys[:, 0].to(device), keys[:, 1:].to(device)
        ).cpu()
    by_step = {}
    training = splits()[0].tolist()
    observed = Counter(map(tuple, winners[training].flatten(0, 1).tolist()))
    for t in test.tolist():
        ix = keys[:, 0] == t
        score = summarize(cnt[ix], lp[ix])
        nearby = [i for i in (t - 1, t + 1) if i in training]
        base = Counter(map(tuple, winners[nearby].flatten(0, 1).tolist()))
        events = list(map(tuple, keys[ix, 1:].tolist()))
        probs = cnt[ix].double() / winners.size(1)

        def overlap(counts):
            n = sum(counts.values())
            return (
                torch.minimum(
                    probs,
                    torch.tensor(
                        [counts[key] / n for key in events], dtype=torch.double
                    ),
                )
                .sum()
                .item()
            )

        score.update(
            neighbor_steps=[i * 8 for i in nearby],
            neighbor_tv=1 - overlap(base),
            pooled_tv=1 - overlap(observed),
            unseen_mass=sum(
                p for p, key in zip(probs.tolist(), events) if key not in observed
            ),
        )
        by_step[str(t * 8)] = score
    return by_step, dict(keys=keys, counts=cnt, log_rates=lp)


def train(out, bank, commit):
    status = json.loads((bank / "progress.json").read_text())
    assert status["verified"] == [1024, 2048] and status["stage"] == "Verified"
    config = json.loads((bank / "config.json").read_text())
    assert config["sources"] == SOURCES and config["query_activations"] is False
    out.mkdir(exist_ok=False)
    t0 = time.monotonic()
    torch.manual_seed(SEED + 7)
    tr, va, te = splits()
    params = dict(
        bank=bank.name,
        model=asdict(CFG),
        tower=asdict(SUBJECT),
        query_activations=False,
        training=(tr * 8).tolist(),
        validation=(va * 8).tolist(),
        testing=(te * 8).tolist(),
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        check=CHECK,
        cap=CAP,
        seed=SEED + 7,
    )
    native.write(out / "config.json", params)
    native.write(out / "progress.json", dict(stage="Loading greedy counts", step=0))
    commit()
    history = load_history(out.parent, "cuda")
    winners = torch.load(bank / "winners.pt", map_location="cpu", weights_only=True)
    assert winners.shape == (257, 1024, 5) and native.safe(winners).all()
    train_data = winners[tr].cuda()
    # Fixed validation sample, independent of optimization. Final test uses every context.
    val_ids = torch.randperm(
        winners.size(1), generator=torch.Generator().manual_seed(SEED + 22)
    )[:32]
    valid = winners[va][:, val_ids].flatten(0, 1).cuda()
    valid_t = va.repeat_interleave(len(val_ids)).cuda()
    tr = tr.cuda()
    net = GreedyEstimator(load_frame(native.SOURCE)).cuda()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.0006, weight_decay=0.02, betas=(0.9, 0.98), fused=True
    )
    best, anchor = float("inf"), float("inf")
    stale = 0
    rows = []
    lr = 0.0006
    total = 0.0

    def publish(stage):
        report = dict(
            step=step,
            stage=stage,
            rows=rows,
            stale=stale,
            best=best,
            best_step=best_step,
            seconds=round(time.monotonic() - t0, 1),
        )
        native.write(out / "progress.json", report)
        print(stage, rows[-1], stale, report["seconds"], flush=True)
        commit()

    for step in range(1, CAP + 1):
        net.train()
        optimizer.param_groups[0]["lr"] = lr * min(1.0, step / 64)
        ids = torch.randint(train_data.size(1), (len(tr),), device="cuda")
        y = train_data[torch.arange(len(tr), device="cuda"), ids]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ce(net, net.memory(history), tr, y)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item()
        if step % CHECK:
            continue
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            val = -log_rates(net, net.memory(history), valid_t, valid).mean().item() / 5
        if not math.isfinite(val):
            raise ArithmeticError("Invalid validation CE")
        rows.append(dict(step=step, val=val, train=total / CHECK, lr=lr))
        total = 0.0
        if val < best:
            best, best_step = val, step
            native.save(
                out / "best.pt",
                dict(weights=net.state_dict(), step=step, validation_ce=val, **params),
            )
        if val < anchor - MIN_DELTA:
            anchor, stale = val, 0
        else:
            stale += 1
            if stale in (4, 8):
                lr = max(0.000015, lr * 0.4)
        publish("Training")
        if stale >= PATIENCE:
            break
    reason = "Validation plateau" if stale >= PATIENCE else "Update cap"
    publish("Scoring untouched checkpoints")
    saved = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(saved["weights"], strict=True)
    by_step, test = evaluate(net.eval(), history, winners, te)
    report = dict(
        reason=reason,
        updates=step,
        best_step=best_step,
        best_validation=best,
        test_ce=sum(v["ce"] for v in by_step.values()) / len(te),
        mean_tv=sum(v["tv"] for v in by_step.values()) / len(te),
        neighbor_tv=sum(v["neighbor_tv"] for v in by_step.values()) / len(te),
        pooled_tv=sum(v["pooled_tv"] for v in by_step.values()) / len(te),
        final=by_step["2048"],
        by_step=by_step,
    )
    native.save(out / "test.pt", test)
    native.write(out / "metrics.json", report)
    publish(reason)
    return {k: v for k, v in report.items() if k != "by_step"}
