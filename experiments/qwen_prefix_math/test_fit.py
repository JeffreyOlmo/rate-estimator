"""CPU checks for paired prefixes, CE accounting, validation and continuation."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import torch
from torch import nn
import torch.nn.functional as F

from .fit import ARMS, FitConfig, fit_pair


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.randn(17, 5), persistent=False)
        self.proj = nn.Linear(5, 7)
        self.unused = nn.Parameter(torch.ones(3))
        self.drop = nn.Dropout(0.15)

    def forward(self, token):
        return self.proj(self.drop(self.table[token]))


def batch_at(t):
    return torch.randint(17, (12,)), torch.randint(7, (12,)), torch.randint(1, 5, (12,))


def loss_fn(net, batch):
    x, y, counts = batch
    return (F.cross_entropy(net(x), y, reduction="none") * counts).sum() / counts.sum()


def validate(net):
    x = torch.arange(12)
    return {"ce": F.cross_entropy(net(x), x % 7), "n": len(x)}


class FitTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(113)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.net = Fixture()
        self.cfg = FitConfig(
            steps=13, check=3, warmup=3, lr=0.03, horizon=4, checkpoint_every=1
        )

    def fit(self, folder, cfg, **options):
        return fit_pair(
            self.net, batch_at, loss_fn, validate, self.out / folder, cfg, **options
        )

    def test_shared_batches_weighting_and_no_future_access(self):
        seen = []

        def log(net, batch):
            x, y, count = batch
            z = net(x)
            ce = (F.cross_entropy(z, y, reduction="none") * count).sum() / count.sum()
            torch.testing.assert_close(
                ce,
                F.cross_entropy(
                    z.repeat_interleave(count, 0), y.repeat_interleave(count)
                ),
            )
            seen.append((x.clone(), z.detach().clone()))
            return ce

        rng = torch.random.get_rng_state()
        models, report = fit_pair(self.net, batch_at, log, validate, self.out, self.cfg)
        torch.testing.assert_close(rng, torch.random.get_rng_state())
        self.assertEqual(len(seen), 2 * self.cfg.steps)
        for t, (a, b) in enumerate(zip(seen[::2], seen[1::2]), 1):
            self.assertTrue(torch.equal(a[0], b[0]))
            if t <= 5:
                self.assertTrue(torch.equal(a[1], b[1]))
        self.assertFalse(torch.equal(seen[-2][1], seen[-1][1]))
        self.assertFalse(report["converged"])
        self.assertEqual(report["meta_updates"], 3)
        self.assertGreater(report["meta_grad_max"], 0)
        self.assertEqual(json.loads((self.out / "fit.json").read_text()), report)
        for name in ARMS:
            model = models[name]
            self.assertFalse(model.training)
            self.assertIs(model.table, self.net.table)
            self.assertIsNot(model.proj.weight, self.net.proj.weight)
            self.assertEqual(
                sum(r[name]["ce"] for r in report["history"]),
                report["cumulative_ce"][name],
            )
            best = torch.load(self.out / f"fit_{name}.pt", weights_only=True)
            self.assertNotIn("table", best["weights"])
            self.assertEqual(best["ce"], min(c["ce"][name] for c in report["checks"]))
            torch.testing.assert_close(model.state_dict(), best["weights"])
            self.assertTrue(torch.equal(model.unused, self.net.unused))

    def test_resume_in_middle_of_block(self):
        expected, full = self.fit("full", self.cfg)
        self.fit("part", replace(self.cfg, steps=6))
        models, report = self.fit("part", self.cfg, resume=True)
        self.assertEqual(report, full)
        for name in ARMS:
            torch.testing.assert_close(
                expected[name].state_dict(), models[name].state_dict(), rtol=0, atol=0
            )
        with self.assertRaises(ValueError):
            self.fit("part", replace(self.cfg, lr=0.004), resume=True)
        with self.assertRaises(FileExistsError):
            self.fit("part", self.cfg)

    def test_stop_both_and_restore_separate_minima(self):
        # Validation readings at steps 0, 2, 4, 6, 8 and 10.
        losses = iter([2, 2, 1, 2, 1.01, 1.5, 1.02, 1.49, 1.5, 1.48])
        seen = []

        def progress(row):
            seen.append(row)

        cfg = replace(self.cfg, check=2, min_steps=0, patience=2, min_delta=0.05)
        _, report = fit_pair(
            self.net,
            batch_at,
            loss_fn,
            lambda m: next(losses),
            self.out,
            cfg,
            progress=progress,
        )
        self.assertTrue(report["converged"])
        self.assertEqual(report["steps"], 8)
        self.assertEqual(report["best"]["fixed"]["step"], 2)
        self.assertEqual(report["best"]["recursive"]["step"], 8)
        self.assertEqual(seen, report["checks"])
        self.assertFalse(seen[-2]["converged"])
        self.assertTrue(seen[-1]["converged"])


if __name__ == "__main__":
    main()
