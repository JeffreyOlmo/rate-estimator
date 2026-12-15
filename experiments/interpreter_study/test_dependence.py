import unittest
import numpy as np
import torch
from .dependence import contrast, risks, crossed


class Paired(unittest.TestCase):
    def test_cancel(self):
        rows = torch.arange(96).view(6, 2, 8)
        q = crossed(rows)
        self.assertEqual(q.shape, (4, 6, 2, 8))
        for k in range(4):
            torch.testing.assert_close(q[k].sort(1).values, rows.sort(1).values)
        v = np.random.default_rng(191).normal(size=(8, 96))
        logp = v[np.arange(8), q.numpy()].sum(-1)[None]
        np.testing.assert_allclose(contrast(logp), 0, atol=1e-12)

    def test_expected(self):
        p = np.array([[0.16, 0.29], [0.51, 0.04]])
        prod = p.sum(0)[None] * p.sum(1)[:, None]
        w = []
        lp = []
        for a, b, c, d in np.ndindex((2, 2, 2, 2)):
            w.append(p[a, b] * p[c, d])
            lp.append([[p[a, b], p[c, d]], [p[a, d], p[c, b]]])
        x = np.log(np.transpose(lp, (1, 0, 2)))[None]
        t = contrast(x).flatten()
        expected = np.sum((p - prod) * np.log(p / prod))
        self.assertAlmostEqual(np.dot(w, t) / 2, expected)
        np.testing.assert_allclose(risks(t, t), 0, atol=1e-12)
        q = np.linspace(-3, 2, len(t))
        self.assertTrue((risks(t, q) >= 0).all())
        np.testing.assert_allclose(risks(t, q), risks(-t, -q))
