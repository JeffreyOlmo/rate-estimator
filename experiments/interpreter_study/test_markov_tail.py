import unittest
from itertools import product

import numpy as np

from .markov_tail import full, exact_kl, draw, score, rates


class Longer(unittest.TestCase):
    def test_factorization(self):
        rng = np.random.default_rng(8732)
        a = rng.dirichlet(np.ones(4), size=(4, 16))
        p, q = np.log(a[:2]), np.log(a[2:])
        for h in range(2, 6):
            left, right = full(p, h), full(q, h)
            naive = []
            for seq in product(range(4), repeat=h):
                prob = np.ones((2, 16)) / 16
                ctx = np.arange(16)
                for y in seq:
                    prob *= a[:2, ctx, y]
                    ctx = (ctx % 4) * 4 + y
                naive.append(prob.sum(1))
            np.testing.assert_allclose(left, np.log(np.stack(naive, 1)), atol=1e-11)
            kl = (np.exp(left) * (left - right)).sum(1) / h
            np.testing.assert_allclose(kl, exact_kl(p, q, h))
            codes = draw(p, 6, 128, 991)
            j = codes[0]
            for y in codes[1 : h - 1]:
                j = j * 4 + y
            np.testing.assert_allclose(
                score(q, codes, h), np.take_along_axis(right, j, axis=1)
            )
            same = rates(left, left, h, "matched", p, p)
            assert all(r["factor2"] == 1 and r["mae"] == 0 for r in same)
            rows = rates(left, right, h, "different", p, q)
            top = next(
                r for r in rows if r["weighting"] == "weighted" and r["below"] == 0
            )
            self.assertAlmostEqual(top["signed"], -h * kl.mean() / np.log(10))
