import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from . import experiment as ex
from .rates import fit
from .check import compare


class RateTests(unittest.TestCase):
    def test_value_and_support(self):
        z = dict(
            pairs=np.array([[1, 2], [1, 3], [2, 4], [3, -1]]),
            subject=np.array([0, 0, 10, 1]),
            train=np.array([100, 500, 80, 0]),
            positive=np.tile([[10], [0], [55], [0]], (1, 7)),
        )
        q, v, b = fit(z)
        self.assertTrue((v[0] > v[1]).all())
        self.assertTrue((v[2] > v[0]).all())
        np.testing.assert_allclose(v[3], b)
        np.testing.assert_allclose(q @ v, (v[2] * 10 + b) / 11)
        np.testing.assert_allclose(q.sum(), 1)

    def test_classifier_ratio_enumerated(self):
        # Every two-bit output has mass 1/4 initially. The classifier tests equality.
        a = torch.tensor(0.7, dtype=torch.double, requires_grad=True)
        p = a.sigmoid()
        plus = torch.stack([p * p, (1 - p) ** 2])
        base = torch.full((1, 1, 2), 0.25, dtype=torch.double)
        approx, _ = ex.transport(base.log(), plus.reshape(1, 1, 2).log(), base.sum(2))
        torch.testing.assert_close(approx.squeeze(), plus.sum())
        g = torch.autograd.grad(approx.log(), a, retain_graph=True)[0]
        torch.testing.assert_close(g, torch.autograd.grad(plus.sum().log(), a)[0])

    def test_jacobian_and_padding(self):
        torch.manual_seed(77)
        torch.set_num_threads(1)
        m = ex.Subject.__new__(ex.Subject)
        m.lm = SimpleNamespace(norm=torch.nn.Identity())
        m.embedding = torch.randn(9, 4)
        w = torch.randn(4, 6)
        r, x = torch.randn(36, 5, 4), torch.randn(36, 5, 6)
        y = torch.randint(0, 9, (36, 5))
        y[::2, 2:] = -1
        rates = torch.rand(3, 4)
        p = rates / rates.sum(1, keepdim=True) / 3
        with patch.object(ex, "SIZE", 3):
            ll, g = m.vector((r, x, y), w, p)
            d = torch.randn_like(w)
            dt = 0.001
            hi, _ = m.vector((r, x, y), w + d * dt)
            lo, _ = m.vector((r, x, y), w - d * dt)
        fd = ((hi - lo) * p.unsqueeze(-1)).sum((1, 2)) / (2 * dt)
        torch.testing.assert_close(
            fd, (g @ d.flatten()).double(), atol=0.005, rtol=0.002
        )
        self.assertEqual(ll.shape, (3, 4, 3))
        r[::2, 2:] = float("nan")
        with patch.object(ex, "SIZE", 3):
            other, _ = m.vector((r, x, y), w)
        torch.testing.assert_close(ll, other)
        b, stats = ex.directions(
            g, ex.natural.Fisher(torch.randn(30, 6), torch.randn(30, 12, 4))
        )
        torch.testing.assert_close(g @ b.T, torch.eye(3), rtol=1e-4, atol=1e-4)

    def test_paired(self):
        pairs = np.array([[1, 0, 0, 0, 1], [1, 1, 1, 0, 0]], dtype=np.uint8)
        x = compare([pairs, pairs], 4)
        self.assertEqual(
            (x["before_hits"], x["after_hits"], x["gained"], x["lost"]), (4, 6, 4, 2)
        )
        self.assertAlmostEqual(x["delta_pp"], 20.0)
