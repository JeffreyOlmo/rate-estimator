"""Supplement. Learn a classifier value function with the project's two directional stacks.

Compress the prefix space without inspecting labels. The first 100k rows supply
the frozen subject distribution q, the next 900k supply the outcome supervision.
Neither test frequencies nor intervention trajectories are used for training.
"""

import csv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .panel import SEED, LABELS, OUT
from .rates import fit
from experiments.interpreter_study.dual import Config, MultiLaw
from experiments.interpreter_study.behaviors import SOURCE, BANK, BEHAVIORS
from experiments.interpreter_study.common import readpt

K = 64
STEPS = 320


def aggregate(z):
    # Fixed buckets picked by subject prefix exposure, never by outcome.
    pairs = z["pairs"]
    choice = np.argsort(-z["subject"], kind="stable")[:K]
    which = np.full(len(pairs), K)
    which[choice] = np.arange(K)
    inputs = np.concatenate([pairs[choice], np.full((1, 2), -2)], 0)

    def ag(a):
        result = np.zeros((K + 1, *a.shape[1:]), dtype=np.float64)
        np.add.at(result, which, a)
        return result

    n = ag(z["train"])
    y = ag(z["positive"])
    q = ag(z["subject"])
    assert np.all(y <= n[:, None]) and n.sum() == 900000 and q.sum() == 100000
    return inputs, q / q.sum(), n, y


class Value(nn.Module):
    def __init__(self, vocab, n):
        super().__init__()
        self.model = MultiLaw(
            Config(
                2,
                1,
                vocab,
                8,
                2,
                depth=2,
                width=64,
                heads=4,
                read_native=False,
                normalize_exchange=True,
            ),
            laws=n,
        )
        self.model.head = nn.Identity()
        self.output = nn.Linear(64, len(LABELS))
        nn.init.zeros_(self.output.bias)
        nn.init.normal_(self.output.weight, std=0.002)

    def forward(self, ids, law):
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[:, -1] = True
        return self.output(self.model(ids, mask, law)[:, -1])


def train():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rows = sorted((OUT / "banks").glob("wc_*.npz"))
    names = [p.stem for p in rows]
    pairs, q, n, k = map(np.stack, zip(*(aggregate(np.load(p)) for p in rows)))
    dictionary, ids = np.unique(pairs, return_inverse=True)
    ids = F.pad(torch.LongTensor(ids.reshape(-1, 2)), (0, 1))
    law = torch.arange(len(names)).repeat_interleave(K + 1)
    model = Value(len(dictionary), len(names))
    # A fixed training-only prompt intercept and 32 prior outcomes per bin
    # regularize conditional odds. Each prompt/class gets constant loss scaling.
    center = (k.sum(1, keepdims=True) + 0.5) / (n.sum(1, keepdims=True)[..., None] + 1)
    offset = torch.logit(torch.from_numpy(center).float())
    mass = torch.tensor(n[..., None] + 32, dtype=torch.float32)
    target = torch.tensor(k + 32 * center, dtype=torch.float32) / mass
    weight = mass / (torch.tensor(center, dtype=torch.float32) * 900000)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        logits = offset + model(ids, law).view_as(target)
        loss = (
            (
                weight
                * F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            )
            .sum(1)
            .mean()
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 80 == 0:
            print(step, loss.item(), flush=True)
    with torch.no_grad():
        v = (offset + model(ids, law).view_as(target)).sigmoid().double().numpy()
    rate = (q[:, :, None] * v).sum(1)
    posterior = q[:, :, None] * v / rate[:, None, :]
    np.testing.assert_allclose(posterior.sum(1), 1.0)
    with (OUT / "learned.npz").open("xb") as f:
        np.savez_compressed(
            f,
            v=v,
            pairs=pairs,
            q=q,
            rate=rate,
            posterior=posterior,
            names=names,
            labels=LABELS,
        )
    with (OUT / "value.pt").open("xb") as f:
        torch.save(
            dict(
                weights=model.state_dict(),
                offset=offset,
                dictionary=torch.tensor(dictionary),
                names=names,
                labels=LABELS,
                pairs=torch.tensor(pairs),
                seed=SEED,
                steps=STEPS,
            ),
            f,
        )


def evaluate():
    a = np.load(OUT / "learned.npz")
    with (OUT / "rate-check.csv").open() as f:
        refs = {(r["prompt"], r["behavior"]): r for r in csv.DictReader(f)}
    assert list(a["labels"]) == list(LABELS)
    order = [sorted(BEHAVIORS).index(k) for k in LABELS]
    records = []
    for j, name in enumerate(a["names"]):
        # The labels in this local prefix sample are disjoint from value training.
        data = readpt(SOURCE / BANK / (name + ".pt"))
        assert max(data["row_ids"]) < 100000
        lookup = {tuple(t): i for i, t in enumerate(a["pairs"][j, :K])}
        rawpairs = [tuple((r + [-1])[:2]) for r in data["responses"]]
        labels = data["labels"][:, order].double().numpy()
        with np.load(OUT / "banks" / (name + ".npz")) as b:
            q, t, base = fit(b)
            assert data["prompt"] == b["prompt"].tolist()
            native = {tuple(x): i for i, x in enumerate(b["pairs"])}
            assert all(q[native[x]] > 0 for x in rawpairs)
            vtable = t[[native[x] for x in rawpairs]]
        vnet = a["v"][j, [lookup.get(x, K) for x in rawpairs]]

        def loss(p):
            return -(labels * np.log(p) + (1 - labels) * np.log1p(-p)).sum(0)

        flat = loss(base)
        for k, evt in enumerate(LABELS):
            row = refs[name, evt]
            est = a["rate"][j, k]
            ref = float(row["reference"])
            records.append(
                dict(
                    prompt=name,
                    behavior=evt,
                    eligible=row["eligible"],
                    rate=est,
                    reference=ref,
                    factor=max(est / ref, ref / est),
                    label_count=int(labels[:, k].sum()),
                    flat_nats=flat[k],
                    table_nats=loss(vtable)[k],
                    neural_nats=loss(vnet)[k],
                )
            )
    with (OUT / "learned-check.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for label in ["all", "eligible", *LABELS]:
        group = [
            r
            for r in records
            if label == "all"
            or (label == "eligible" and r["eligible"] == "True")
            or r["behavior"] == label
        ]
        factors = np.array([r["factor"] for r in group])
        print(
            label,
            len(group),
            sum(factors <= 2),
            round(np.median(factors), 4),
            {
                k: round(sum(r[k] for r in group), 2)
                for k in ("flat_nats", "table_nats", "neural_nats")
            },
        )


if __name__ == "__main__":
    train()
    evaluate()
