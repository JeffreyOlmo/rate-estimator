"""Synthetic paired contrasts and actual-spend accounting, without a model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import torch

from . import analysis


class Analysis(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        rates = dict(
            start=0.20,
            pretrained=0.10,
            rl=0.35,
            fixed=0.45,
            recursive=0.50,
            fixed_1759=0.55,
            recursive_1759=0.45,
            fixed_mid=0.40,
            recursive_mid=0.42,
            rl_mid=0.30,
        )
        rows = []
        for i in range(64):
            y = i % 4
            methods = {}
            for name, p in rates.items():
                v = [0.0] * 4
                v[y], v[(y + 1) % 4] = p, 1 - p
                methods[name] = dict(
                    actions=[y, y, (y + 1) % 4, (y + 1) % 4], probs=[v] * 4
                )
            rows.append(
                dict(
                    id=str(i),
                    gold=y,
                    cluster=i // 4,
                    level=4 + (i // 16) % 2,
                    methods=methods,
                )
            )
        summary = {
            name: {
                "single": 0.5,
                "expected": p,
                "pass@1": 0.5,
                "pass@2": 0.5,
                "pass@4": 1.0,
                "majority@1": 0.5,
                "majority@2": 0.5,
                "majority@4": 0.5,
            }
            for name, p in rates.items()
        }
        bench = dict(
            n=64,
            seed=100,
            repeats=4,
            methods=summary,
            inference_flops={"1": 100, "2": 140, "4": 220},
        )
        opt = dict(
            plan=dict(n=64),
            prices=dict(cap=7680, single=100),
            runs={
                name: dict(steps=11, spent=7321, midpoint=dict(step=4, spent=2601))
                for name in ("rl", "fixed", "recursive", "fixed_1759", "recursive_1759")
            },
        )
        for name, data in (
            ("optimization", opt),
            ("questions", rows),
            ("benchmark", bench),
        ):
            (self.out / (name + ".json")).write_text(json.dumps(data))

    def test_comparison(self):
        with patch.object(analysis.eval_math, "BOOTSTRAPS", 256):
            report = analysis.analyze(self.out)
        self.assertEqual(report, json.loads((self.out / "comparison.json").read_text()))
        pairs = report["paired"]
        for name, delta in {
            "recursive-fixed": 0.05,
            "recursive_1759-fixed_1759": -0.10,
            "recursive_mean-fixed_mean": -0.025,
            "recursive_mid-rl_mid": 0.12,
            "rl-start": 0.15,
            "fixed-rl": 0.10,
            "recursive_1759-rl": 0.10,
            "fixed-start_pass@4": -0.55,
            "fixed-start_majority@4": -0.05,
            "fixed_majority@4-start_majority@4": 0.0,
        }.items():
            row = pairs[name]
            self.assertAlmostEqual(row["delta"], delta)
            self.assertAlmostEqual(row["cluster"]["low"], delta)
            self.assertAlmostEqual(row["high"], delta)
            self.assertEqual(row["n"], 64)
            self.assertEqual(row["cluster"]["n"], 16)
            self.assertEqual(report["levels"]["5"]["paired"][name]["cluster"]["n"], 8)
        curve = {r["name"]: r for r in report["curve"]}
        self.assertEqual(curve["fixed_mid"]["total_flops"], 2601 + 6400)
        self.assertEqual(curve["fixed_mid"]["steps"], 4)
        self.assertEqual(curve["fixed"]["flops_per_problem"], 100 + 7321 / 64)
        self.assertEqual(curve["start_majority@4"]["total_flops"], 64 * 220)
        self.assertEqual(curve["start_pass@2"]["success"], 0.5)

    def test_corrupt_input(self):
        path = self.out / "questions.json"
        rows = json.loads(path.read_text())
        rows[0]["gold"] = 1
        path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            analysis.analyze(self.out)
        self.assertFalse((self.out / "comparison.json").exists())


if __name__ == "__main__":
    main()
