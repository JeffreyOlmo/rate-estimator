"""Online accounting, newest-record differentiation and stage ordering."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
import json

import torch

from . import test_reader
from .bank import Bank, cpu_state
from .benchmark import Plan, optimize, prices, require_fit, trial, transfer
from .estimate import verify_updates
from .test_subject import _SumLM
from .subject import Subject
from .prompts import CHOICES, CUE
from .subject import Adapter


class ComparisonTests(TestCase):
    def setUp(self):
        t = test_reader.ReaderTests()
        t.setUp()
        self.history = t.records
        self.reader = t.reader.eval().requires_grad_(False)
        adapter = Adapter(t.table.shape[1], 3)
        self.model = SimpleNamespace(table=t.table, adapter=adapter, adapt=adapter)
        self.train = {"x": t.x[:, : t.cfg.prefix], "y": torch.arange(4)}
        self.plan = Plan(n=32, batch=4)
        self.t = t

    def test_roll(self):
        records = self.history[-self.reader.cfg.history :]
        snapshot = cpu_state(self.model)
        success, nxt, price = trial(
            self.model,
            self.reader,
            records,
            self.history[0],
            **self.train,
            measure=True,
        )
        self.assertTrue(0 < success < 1)
        self.assertGreater(price["backward"], 0)
        self.assertTrue(all(p.grad is None for p in self.reader.parameters()))
        self.assertGreater(self.model.adapter.up.weight.grad.norm(), 0)
        self.assertTrue(
            all(torch.equal(snapshot[k], v) for k, v in cpu_state(self.model).items())
        )
        self.assertIs(nxt[-2]["tokens"], records[-1]["tokens"])
        self.assertIs(nxt[-1]["base"], self.history[0]["base"])
        self.assertFalse(nxt[-2]["trace"].requires_grad)
        self.assertFalse(nxt[-1]["pre"].requires_grad)
        self.assertIsNone(nxt[-1]["trace"])
        with torch.no_grad():
            self.model.adapter.up.weight.add_(0.1)
        s2, after, p2 = trial(
            self.model, self.reader, nxt, self.history[1], **self.train, measure=True
        )
        self.assertEqual(price, p2)
        self.assertGreater(after[-2]["trace"][:, :, -12:].norm(), 0)
        self.assertTrue(torch.isfinite(s2))

    def test_budget(self):
        _, _, p = trial(
            self.model,
            self.reader,
            self.history[1:],
            self.history[0],
            **self.train,
            measure=True,
        )
        cost = p["total"]
        deferred = {}
        states = dict(start=cpu_state(self.model))
        stats, mid = optimize(
            self.model,
            self.train,
            self.plan,
            cost * 7 + 3,
            0.001,
            lambda msg: None,
            "fixed",
            reader=self.reader,
            archive=self.history,
            deferred=deferred,
        )
        self.assertEqual(stats["steps"], 7)
        self.assertEqual(mid["step"], 3)
        self.assertEqual(stats["remaining"], 3)
        self.assertAlmostEqual(stats["trace"][-1]["distance"], 0.001)
        self.assertTrue(all(r["grad_norm"] > 0 for r in stats["trace"]))
        states["fixed"] = cpu_state(self.model)
        questions = [
            dict(methods={method: dict(probs=[[0.25] * 4]) for method in states})
            for _ in range(4)
        ]
        obs = transfer(
            self.model,
            states,
            self.history,
            deferred,
            **self.train,
            questions=questions,
        )
        self.assertEqual(obs["fixed"]["realized_gain"], 0)
        self.assertGreater(obs["fixed"]["predicted_change_tv"], 0)
        torch.testing.assert_close(cpu_state(self.model), states["fixed"])

    def test_verify_chronology(self):
        model = Subject(_SumLM(), rank=3)
        data = dict(initial=cpu_state(model), records=[], versions=[])
        with torch.no_grad():
            for _ in range(3):
                base = torch.randn(2, 9, 8)
                pre = model.adapt(base)
                model.adapter.up.weight.add_(0.1)
                data["records"].append(dict(base=base, pre=pre, post=model.adapt(base)))
                data["versions"].append(cpu_state(model))
        data["final"] = cpu_state(model)
        diagnostics = verify_updates(data, model)
        self.assertEqual(len(diagnostics), 3)
        self.assertGreater(diagnostics[1]["next_first_token_tv"], 0)
        data["versions"].reverse()
        with self.assertRaises(AssertionError):
            verify_updates(data, model)

    def test_match(self):
        p = prices(Bank(), CUE, CHOICES, Plan())
        self.assertEqual(p["cap"] + 512 * p["single"], 512 * p["sampled"])
        self.assertLess(p["sampled"], 4 * p["single"])

    def test_gate(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rates.json"
            meta = dict(
                seeds=[1, 2],
                runs={"1": dict(converged=True), "2": dict(converged=False)},
                converged=True,
            )
            path.write_text(json.dumps(meta))
            with self.assertRaises(RuntimeError):
                require_fit(path.parent)
            meta["runs"]["2"]["converged"] = True
            path.write_text(json.dumps(meta))
            self.assertEqual(meta, require_fit(path.parent))
