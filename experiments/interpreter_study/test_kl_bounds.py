import unittest
import numpy as np
from .kl_bounds import required, floor_coverage


class Bounds(unittest.TestCase):
    def test_mass(self):
        for c in (1.5, 2.0, 10.0, 100.0):
            for b in (0.00001, 0.1, 0.5, 0.75, 0.99):
                threshold = required(b, c)
                # Optimize independently on a fine grid over both tails.
                a = np.linspace(0, b, 50001)
                mid = (1 - a / c - c * (b - a)) / (1 - b)
                ok = (1 / c <= mid) & (mid <= c)
                candidates = (2 * a[ok] - b) * np.log(c) - (1 - b) * np.log(mid[ok])
                self.assertLessEqual(threshold, np.min(candidates) + 1e-12)
                self.assertLess(np.min(candidates) - threshold, 1e-5)
                self.assertAlmostEqual(floor_coverage(threshold, c), 1 - b)
                self.assertAlmostEqual(floor_coverage(threshold, c, mass=b), 0.0)
            self.assertEqual(floor_coverage(0.0, c), 1.0)
            self.assertEqual(floor_coverage(required(1.0, c), c), 0.0)
            self.assertAlmostEqual(required(1e-10, c) / 1e-10, np.log(c) - 1 + 1 / c)

    def test_arbitrary_laws(self):
        rng = np.random.default_rng(204513)
        for _ in range(100):
            p, q = rng.dirichlet(np.ones(127), size=2)
            for c in (1.5, 2, 5):
                bad = (q / p > c) | (p / q > c)
                self.assertGreaterEqual(
                    np.dot(p, np.log(p / q)), required(p[bad].sum(), c)
                )
