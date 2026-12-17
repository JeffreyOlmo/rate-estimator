"""No Qwen download. Verify accounting, paired draws and uncertainty on a tiny LM."""

import json
from pathlib import Path
import tempfile
from unittest import TestCase, main
from unittest.mock import patch

import torch

from . import compute, eval_math as ev
from .subject import Subject
from .test_subject import _SumLM


class Evaluation(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_paired_cluster_resampling(self):
        diff = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).repeat(16)[
            :, None
        ]
        level = torch.arange(64) // 32
        problem = ev._intervals(diff, level, torch.arange(64), 50)[0]
        groups = ev._intervals(diff, level, torch.arange(64) // 4, 50)[0]
        self.assertLess(problem["low"], 0.25)
        self.assertGreater(problem["high"], 0.25)
        self.assertEqual(groups, dict(n=16, low=0.25, high=0.25))
        self.assertEqual(ev._mc_se(torch.ones(12, 4)), 0)
        self.assertIsNone(ev._mc_se(torch.ones(12, 1)))

    def test_evaluation(self):
        n = 64
        subj = Subject(_SumLM(), rank=3).eval()
        test = dict(
            x=torch.randint(31, (n, 12)),
            y=torch.arange(n) % 4,
            id=[str(i) for i in range(n)],
            level=torch.arange(n) // 16 % 2 + 4,
            topic=["Geometry"] * n,
            choices=[[str(4 * (i // 4) + j) for j in range(4)] for i in range(n)],
        )
        original = {k: v.clone() for k, v in subj.adapter.state_dict().items()}
        altered = {**original, "up.weight": torch.randn_like(original["up.weight"])}
        states = dict(start=original, fixed=original, recursive=altered, rl=altered)
        progress = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ev, "BOOTSTRAPS", 512),
            patch.object(subj, "generate", wraps=subj.generate) as gen,
        ):
            report = ev.evaluate(
                subj,
                test,
                states,
                3,
                [6, 8],
                [1, 2, 3, 4],
                progress.append,
                Path(tmp),
                n=n,
                repeats=4,
                batch=24,
            )
            rows = json.loads((Path(tmp) / "questions.json").read_text())
        self.assertEqual(gen.call_count, 12)
        for call in gen.call_args_list:
            self.assertEqual(len(call.args), 5)
            self.assertEqual(call.kwargs, dict(repeats=4))
        torch.testing.assert_close(subj.adapter.state_dict(), original)
        self.assertEqual(len(progress), 4)
        self.assertEqual(len(rows), n)
        self.assertEqual(report["levels"]["5"]["n"], n // 2)
        self.assertEqual(report["prompt_checks"]["clusters"], n // 4)
        self.assertEqual(len(report["paired"]), 6)
        self.assertEqual(report["methods"]["start"], report["methods"]["fixed"])
        self.assertEqual(report["methods"]["recursive"], report["methods"]["rl"])
        expected = report["paired"]["fixed-start"]["expected"]
        self.assertEqual(
            [expected[k] for k in ("delta", "low", "high", "mc_se")], [0] * 4
        )
        self.assertEqual(expected["cluster"]["n"], 16)
        self.assertNotEqual(report["paired"]["recursive-fixed"]["expected"]["delta"], 0)
        for q in rows:
            self.assertEqual(q["methods"]["start"], q["methods"]["fixed"])
            self.assertEqual(q["methods"]["recursive"], q["methods"]["rl"])
            self.assertNotIn("reasoning", q["methods"]["rl"])
        for name in states:
            prob = [p[q["gold"]] for q in rows for p in q["methods"][name]["probs"]]
            self.assertAlmostEqual(
                sum(prob) / len(prob), report["methods"][name]["expected"]
            )
        for k in (1, 2, 4):
            cost = compute.generate(1, 12, 3, 2, k, 3, 4, fallback=True)
            self.assertEqual(report["inference_flops"][str(k)], cost)
        self.assertEqual(report["evaluation_flops"], n * len(states) * cost)
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    main()
