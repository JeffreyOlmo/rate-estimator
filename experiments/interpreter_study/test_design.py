import json
import unittest
from pathlib import Path


class TestMatrix(unittest.TestCase):
    def test_dependencies(self):
        matrix = json.loads(Path(__file__).with_name("matrix.json").read_text())
        for filename in (
            "supplement.json",
            "replicate.json",
            "mechanism.json",
            "blocks.json",
            "qmore.json",
            "qsplit.json",
            "alignment.json",
            "longer.json",
        ):
            extra = json.loads(Path(__file__).with_name(filename).read_text())
            self.assertFalse(set(extra).intersection(matrix))
            matrix.update(extra)
        plan = json.loads(Path(__file__).with_name("conditional_plan.json").read_text())
        reference = matrix["qscore1"]["config"]
        parts = [matrix["qscore1" + key]["config"] for key in ("a", "b")]
        self.assertEqual(
            [name for group in parts for name in group["arms"]], reference["arms"]
        )
        for group in parts:
            self.assertEqual({**group, "arms": reference["arms"]}, reference)
        for key in plan["include"]:
            self.assertIn("reference", matrix[key]["config"])
            self.assertEqual(
                matrix[key]["config"]["data"], plan["marginal"]["config"]["data"]
            )
        names = {"s-balanced-1": {}, "online": {}}
        for job in matrix.values():
            self.assertNotIn(job["name"], names)
            names[job["name"]] = job["config"]
            if job["stage"] in ("gelu", "finite", "qtrain", "meta"):
                for arm in job["config"]["arms"]:
                    key = arm["name"]
                    self.assertNotIn(key, names)
                    names[key] = {**job["config"], **arm}
                    if "resume" in arm:
                        self.assertIn(arm["resume"], names)
        for job in matrix.values():
            if job["stage"] not in (
                "score",
                "edits",
                "finite_eval",
                "meta_eval",
                "qscore",
                "dependence",
            ):
                continue
            for arm in job["config"]["arms"]:
                opts = {"name": arm} if isinstance(arm, str) else arm
                cfg = names[opts["name"]]
                if (
                    "step" in opts
                    and opts["step"] != "last"
                    and opts["name"] != "online"
                ):
                    self.assertIn(opts["step"], cfg.get("retain", []))
                if cfg.get("rolling"):
                    self.assertFalse(opts.get("aux"))
                if "data" in cfg:
                    self.assertEqual(cfg["data"], job["config"]["data"])
                if opts.get("trace"):
                    self.assertIn(
                        cfg.get("access", "native"), ("native", "combined", "both")
                    )

    def test_mask_control(self):
        from .evaluation import tune_proposal, variances
        import torch

        u = torch.tensor([[0.0, -7.0, -10.0], [-5.0, -1.0, -13.0]], dtype=torch.float64)
        self.assertEqual(float(tune_proposal(-u, u)), 0.0)
        self.assertGreater(float(tune_proposal(u, u)), 0.0)
        prior = variances(u, u * 0)
        weighted = variances(u, u * tune_proposal(u, u))
        self.assertLess(weighted[:, 0].mean(), prior[:, 0].mean())
