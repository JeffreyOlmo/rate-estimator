import unittest
import torch
import numpy as np
from .accounting import scoring_mass, arc_pretraining, work_example
from .analysis import paired, confidence, query_panel, errors
from .analysis_controls import change_summary
from .comparisons import interval, digest
from .longrun import project, crossing
from .dual import mask_plan


class TestScience(unittest.TestCase):
    def test_threshold(self):
        p = dict(floor=6, scale=0.5, exponent=0.25)
        self.assertEqual(crossing(p, 100, 5)["state"], "unreachable")
        self.assertEqual(crossing(p, 100, 7)["state"], "already")
        r = crossing(p, 100, 6.25)
        self.assertAlmostEqual(r["step"], 1600)
        self.assertAlmostEqual(project(p, 100, r["step"]), 6.25)

    def test_exposure(self):
        torch.set_num_threads(1)
        gen = torch.Generator().manual_seed(86087)
        n, m, b = 2, 2, 80000
        pos = torch.arange(n + m)[None]
        for mode in (
            "gap",
            "one",
            "scoring",
            "balanced",
            "mixed",
            "random",
            "inverse",
            "equal",
        ):
            hidden, score, _ = mask_plan(mode, b, n, m, gen, "cpu")
            for j in [1, 2]:
                desired = (pos < n) | (pos >= n + j - 1)
                present = ((hidden == desired).all(1) & score[:, n + j - 1]).float()
                freq, weight = scoring_mass(mode, n, m, j)
                self.assertAlmostEqual(float(present.mean()), freq, delta=0.006)
                self.assertAlmostEqual(
                    float((present / score.sum(1)).mean()), weight, delta=0.006
                )

    def test_stats(self):
        p = paired(np.arange(10), np.arange(10) - 1)
        self.assertEqual((p["mean"], p["lo"], p["hi"]), (1, 1, 1))
        grouped = digest([[1, 2], [3, 4], [5, 6]], [1, 3])
        self.assertEqual(grouped["n_clusters"], 2)
        self.assertEqual(grouped["value"], 3.75)
        self.assertEqual(grouped["seed2"], 3.75)
        combo = interval([9, 81], comparison=[1, 9], sqrt=True)
        self.assertEqual((combo["lo"], combo["hi"]), (3, 3))
        h = confidence(0, 100)
        self.assertEqual(h[0], 0)
        self.assertTrue(0 < h[1] < 0.04)
        x = np.array([1.0, 0.0, 8.0, -6.0])
        result = change_summary(x, x)
        self.assertEqual(
            (result["n1000"], result["slope"], result["ratio"]), (1, 1.0, 0.0)
        )
        self.assertEqual(change_summary(x, x * 0)["ratio"], 1.0)
        exact = errors(np.zeros(40))
        self.assertEqual(exact["coverage2"], 1.0)
        self.assertGreater(arc_pretraining(), 1.0e18)
        self.assertGreater(
            work_example(
                dict(access="native", width=64, depth=2, mode="balanced"), 34, 8
            )["student"],
            1e6,
        )

    def test_selection(self):
        rng = np.random.default_rng(783)
        truth = rng.normal(size=(8, 5, 4)) - 33.0
        kind = np.tile(np.array([0, 0, 1, 2, 2]), (8, 1))
        ref = dict(truth=truth, kind=kind, seen=np.zeros_like(truth))
        idx = np.tile([0, 2, 4], (8, 1))
        before, after = [], []
        pred = truth[:, [0, 2, 4]] + 1
        query_panel("same", pred, ref, before, after, index=idx)
        self.assertTrue(all(r["n"] == 8 for r in before))
        self.assertAlmostEqual(before[0]["signed_decades"], 1 / np.log(10.0))
        self.assertTrue(all(r["coverage2"] == 0 for r in after))


class TestPromptSkill(unittest.TestCase):
    def test_specificity(self):
        from .prompt_skill import score

        p = [0.04, 0.2, 0.02]
        fit = score(p, p, 512, 2048)
        self.assertEqual(fit["hit"], 1.0)
        self.assertAlmostEqual(fit["mse"], 0.0)
        self.assertLess(fit["corrected"], 0.0)
        flat = score([0.1] * 3, p, 512, 2048)
        self.assertAlmostEqual(flat["gain"], 0.0)
        self.assertAlmostEqual(flat["reduction"], 0.0)
