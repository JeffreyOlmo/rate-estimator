import unittest
import itertools
import math
import numpy as np
import torch

from .dual import MultiLaw, Config, MarkerHead, DenseHead, full_logp, mask_plan
from .evaluation import (
    input_scores,
    local_product,
    backoff,
    consistency,
    variances,
    residual_variance,
    oracle,
    isolated,
)
from .forecast import lock
from .novelty import lookup, pair_probabilities
from .timing import vectorized
from .conditional import prefix_weights, mix, normalized, kl, marginalized_kl


class TestEvaluation(unittest.TestCase):
    def test_matched(self):
        u = np.array([[0.0, -0.09, 0.02, 0.08, -3.0], [0, 0, 5, 6, 0]])
        kind = np.array([[0, 0, 1, 1, 2], [0, 0, 1, 1, 2]])
        pairs = pair_probabilities(u, kind, 0.12)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(set(pairs[:, 0]), {0})
        self.assertEqual(len(set(pairs[:, 1])), 2)
        self.assertEqual(len(set(pairs[:, 2])), 2)
        self.assertEqual(len(pair_probabilities(u, kind, 0.01)), 0)

    def test_parallel_scoring(self):
        xy = torch.cat((self.x, self.q[: len(self.x)]), 1)
        expected = isolated(self.model, xy, self.law, 2)
        torch.testing.assert_close(vectorized(self.model, xy, self.law, 2), expected)

    def test_component_counts(self):
        t = torch.tensor([[1, 4, 1, 4, 1], [1, 4, 4, 1, 4]])
        q = torch.tensor([[1, 4, 1, 4, 1], [1, 4, 3, 1, 4]])
        for size in range(1, 5):
            values = [
                tuple(a)
                for row in t.tolist()
                for a in [row[j : j + size] for j in range(6 - size)]
            ]
            expected = torch.tensor(
                [
                    [values.count(tuple(row[j : j + size])) for j in range(6 - size)]
                    for row in q.tolist()
                ]
            )
            torch.testing.assert_close(lookup(t, q, size, 48262), expected)

    def test_unbiased_correction(self):
        true = torch.tensor([[0.1, 0.5, 0.3]], dtype=torch.double)
        proxy = torch.tensor([[0.2, 0.2, 0.9]], dtype=torch.double)
        q = 0.9 * proxy / proxy.sum() + 0.1 / 3
        values = proxy.mean() + (true - proxy) / 3 / q
        torch.testing.assert_close((q * values).sum(), true.mean())
        expected = (q * (values / true.mean() - 1).square()).sum(1)
        computed = residual_variance(true.log(), proxy.log(), proxy.log())
        torch.testing.assert_close(computed, expected)
        z = residual_variance(true.log(), true.log(), proxy.log())
        torch.testing.assert_close(z, torch.zeros_like(z))

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(641)
        self.model = MultiLaw(Config(2, 3, 3, 8, 2, width=8, depth=2), 1).eval()
        self.x = torch.tensor(list(itertools.product(range(3), repeat=2)))
        self.q = torch.tensor(list(itertools.product(range(3), repeat=3)))
        self.law = torch.tensor([0])

    @torch.no_grad()
    def test_marginalized_loss(self):
        prob = torch.randn(9, 3, 3).double().softmax(-1)
        y = torch.tensor([0, 1, 2])
        index = y[None, :, None].expand(9, 3, 1)
        lp = prob.gather(-1, index).squeeze(-1).log().cumsum(-1)
        w = prefix_weights(lp)
        m = normalized(mix(prob, w))
        expected = lp.exp().mean(0).log()
        torch.testing.assert_close(m[torch.arange(3), y].log().cumsum(0), expected)
        torch.testing.assert_close(kl(m, m), torch.zeros(3, dtype=torch.double))
        xy = torch.cat([self.x[:1], y[None]], 1)
        factors = isolated(self.model, xy, self.law, 2)
        measured = marginalized_kl(self.model, xy, self.law, 2, m[None], factors)
        # Sequential prediction from explicit normalization over all continuations.
        all_xy = torch.cat([self.x[:1].expand(27, -1), self.q], 1)
        q = isolated(self.model, all_xy, self.law, 2).sum(1).exp()
        for j in range(3):
            seen = (self.q[:, :j] == y[:j]).all(1)
            dist = torch.stack([q[seen & (self.q[:, j] == v)].sum() for v in range(3)])
            truth = kl(m[j], dist / dist.sum())
            torch.testing.assert_close(measured[0, j], truth, atol=1e-6, rtol=1e-5)

    @torch.no_grad()
    def test_marginal(self):
        m, x, q, law = self.model, self.x, self.q, self.law
        allp = local_product(m, x, q, law).exp()
        torch.testing.assert_close(oracle(allp.log(), allp.log()), allp.mean(1).log())
        torch.testing.assert_close(
            oracle(allp.log())[:, -1].exp().sum(),
            torch.tensor(1.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            allp[:, :, -1].sum(0), torch.ones(9, dtype=torch.float64)
        )
        for ar in (True, False):
            score = input_scores(m, x, q, law, 3, ar)
            torch.testing.assert_close(
                score.exp().sum(1), torch.ones(27, dtype=torch.float64)
            )
            z = input_scores(m, x, q, law, 0, ar)
            torch.testing.assert_close(z, z[:1].expand_as(z))
        p = backoff(q[:12], q, 3)
        self.assertAlmostEqual(np.exp(p.sum(1)).sum(), 1.0)
        xy = torch.cat([x, q[: len(x)]], 1)
        f = m.score_factors(xy, law)
        res = consistency(m, xy, law, 2, f)
        ix = torch.arange(len(x))
        diff = input_scores(m, x, q, law, 0, True) - input_scores(m, x, q, law, 3, True)
        joint = allp[ix, ix, -1].log() + diff[ix, ix] - f.sum(1)
        torch.testing.assert_close(joint, res["bayes"], rtol=1.0e-5, atol=3.0e-6)

    @torch.no_grad()
    def test_shared_step(self):
        model = MultiLaw(Config(4, 1, 3, 8, 2, width=8, depth=2), 1).eval()
        local = local_product(model, self.x, self.q, self.law)
        self.assertLess(float((local[:, :, -1].exp().sum(0) - 1).abs().max()), 1.0e-6)
        x = self.x[:1].expand(len(self.q), -1)
        ids = torch.cat((x, self.q), 1)
        p = isolated(model, ids, self.law, 2)
        self.assertAlmostEqual(float(p.sum(-1).exp().sum()), 1.0, places=5)
        ids[:, :2] = 1
        torch.testing.assert_close(isolated(model, ids, self.law, 2), p)

    def test_variance(self):
        h = torch.tensor(
            [[0.001, 0.1, 0.3], [1.0e-125, 1.0e-127, 1.0e-128]], dtype=torch.float64
        )
        a = torch.tensor([[0.1, 0.7, 0.2], [0.03, 0.01, 0.96]], dtype=torch.float64)
        d = 0.1
        t = variances(h.log(), a.log(), d)
        n = h.shape[1]
        q = d / n + (1 - d) * a
        p = h.mean(1)
        forced = (q * (h / n / q - p[:, None]).square()).sum(1) / p.square()
        indicators = ((h / n**2 / q).sum(1) - p.square()) / (p * (1 - p))
        torch.testing.assert_close(t, torch.stack([forced, indicators], 1))
        torch.testing.assert_close(variances(h.log(), a * 0)[:, 1], p * 0 + 1)
        self.assertTrue((variances(h.log(), h.log())[:, 0] < forced).all())

    def test_heads(self):
        for head in (
            MarkerHead(8, 518),
            DenseHead(8, 518),
            DenseHead(8, 518, torch.randn(5, 518)),
        ):
            h = torch.randn(5, 8, requires_grad=True)
            allp = full_logp(head, h)
            torch.testing.assert_close(allp.exp().sum(1), torch.ones(5))
            ids = torch.tensor([0, 511, 34, 516, 517])
            z = head.logp(h, ids)
            torch.testing.assert_close(z, allp[torch.arange(5), ids])
            z.mean().backward()
            self.assertTrue(h.grad.isfinite().all())

    def test_paired(self):
        streams = []
        for mode in ["random", "gap", "mixed", "scoring", "balanced"]:
            g = torch.Generator().manual_seed(655)
            mask_plan(mode, 16, 33, 8, g, "cpu")
            streams.append(torch.randint(512, (16,), generator=g))
        self.assertTrue(all(torch.equal(streams[0], s) for s in streams))

    def test_forecast(self):
        curve = [
            dict(step=k, nll=2 + 5 * (k / 4096) ** (-0.5))
            for k in range(512, 8193, 512)
        ]
        fit = lock(curve, 4096)
        curve[-1]["nll"] = 123.0
        self.assertEqual(fit, lock(curve, 4096))
        self.assertAlmostEqual(fit["forecast"]["8192"]["power"], 2 + 5 / math.sqrt(2))
