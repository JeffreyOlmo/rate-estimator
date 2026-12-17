"""CPU checks for the extended trajectory without external checkpoints."""

import math
import unittest

import torch

from .qwen_long import LongRun, GAIN, short_delta, count_baselines
from .qwen_grid import Tower, FixedHead, restore_head, model_inputs


class LongRunTest(unittest.TestCase):
    def test_causal_kernel_value_and_gradient(self):
        # Compute the recurrent definition serially without triangular products.
        rng = torch.Generator().manual_seed(51)
        for n in (1, 5, 32):
            q, k, v = [
                torch.randn(2, n, 3, 8, generator=rng, requires_grad=True)
                for _ in range(3)
            ]
            decay = (-torch.rand(2, n, 3, generator=rng)).requires_grad_()
            beta = torch.rand(2, n, 3, generator=rng, requires_grad=True)
            args = (q, k, v, decay, beta)
            actual = short_delta(*args, use_qk_l2norm_in_kernel=True)[0]
            hidden = torch.zeros(2, 3, 8, 8)
            ys = []

            def norm(x):
                return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

            for t in range(n):
                kt = norm(k[:, t])
                hidden = hidden * decay[:, t].exp()[..., None, None]
                error = v[:, t] - (kt.unsqueeze(-2) @ hidden).squeeze(-2)
                hidden = (
                    hidden
                    + kt[..., None] * error.unsqueeze(-2) * beta[:, t][..., None, None]
                )
                ys.append(
                    (norm(q[:, t]).unsqueeze(-2) @ hidden).squeeze(-2) / math.sqrt(8)
                )
            ref = torch.stack(ys, 1)
            torch.testing.assert_close(actual, ref, atol=1e-6, rtol=1e-5)
            weight = torch.randn(ref.shape, generator=rng)
            for a, b in zip(
                torch.autograd.grad((ref * weight).sum(), args),
                torch.autograd.grad((actual * weight).sum(), args),
            ):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)

    def test_gain_and_native_step_ids(self):
        plan = LongRun(1024)
        self.assertEqual(plan.params()["subject_tokens"], 1048576)
        self.assertAlmostEqual(plan.lr(64), plan.peak_lr)
        self.assertAlmostEqual(plan.lr(1024), plan.peak_lr / 10)
        text = torch.zeros(129, 33, dtype=torch.long)
        table = torch.randn(10, 5)
        history = dict(
            steps=128,
            text=text,
            features=torch.zeros(129, 1),
            frozen_head=True,
            gain=GAIN,
        )
        head = FixedHead(restore_head(table, history, Tower(gain=GAIN)))
        torch.testing.assert_close(head.initial, table * GAIN)
        head.stride = plan.stride
        paths = torch.zeros(1, 129, 6, dtype=torch.long)
        spans = torch.ones(1, 129, 2, 5, dtype=torch.bool)
        data = (paths, spans, paths, None, None, None, text, None, head)
        steps = model_inputs(data, 0)[0]
        torch.testing.assert_close(steps, torch.arange(0, 1025, 8))

    def test_extension(self):
        from pathlib import Path

        plan = LongRun(1024, parent=Path("first"))
        self.assertEqual(plan.params()["subject_steps"], 2048)
        self.assertEqual(plan.params()["subject_tokens"], 2097152)
        self.assertEqual(plan.params()["start_step"], 1024)
        self.assertEqual(plan.offset + 128 * plan.stride, 2048)
        self.assertLess(plan.lr(1), plan.lr(64))
        self.assertLess(plan.lr(1024), plan.lr(64))

    def test_count_baselines(self):
        train = torch.tensor([[1, 2, 1], [1, 2, 2]])
        dev = torch.tensor([[1, 2, 1], [0, 2, 2]])
        report = count_baselines(train, dev, 4)
        p1, p2 = 1.1 / 4.4, 3.1 / 4.4
        self.assertAlmostEqual(
            report["unigram"]["ce"], -(math.log(p1) + 3 * math.log(p2)) / 4
        )
        observed = [(2 + 10 * p2) / 12, (1 + 10 * p1) / 12, p2, (1 + 10 * p2) / 12]
        self.assertAlmostEqual(
            report["bigram"]["ce"], -sum(map(math.log, observed)) / 4
        )

    def test_pile_probe_endings(self):
        plan = LongRun(1024)
        c = Tower(vocab=1000)
        g = torch.Generator().manual_seed(2)
        plan.train = torch.randint(c.vocab, (8, 32, 33), generator=g)
        plan.dev = torch.randint(c.vocab, (512, 33), generator=g)
        prefixes, ends = plan.extra_probes(c, 8)
        self.assertTrue((prefixes[:, 0] == c.start).all())
        torch.testing.assert_close(prefixes[:, 1:], plan.dev[128:136, :4])
        torch.testing.assert_close(ends[:, 0], plan.dev[128:136, 4])
        self.assertTrue(all(len(row.unique()) == 256 for row in ends))
