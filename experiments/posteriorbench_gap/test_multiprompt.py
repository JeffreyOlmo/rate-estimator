"""Prompt conditioning, leakage and per-prompt denominators."""

from pathlib import Path
import tempfile
import unittest

import torch

from .model import Config, Estimator
from .audit import prompt_panels
from .multiprompt import PromptEstimator, monitor, package_rates
from .sampled_eval import joint_factors
from .score import score
from .test_sampled import tiny


class MultiPromptTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(1)
        self.cfg = Config(2, 3, 19, 7, 2, width=8, heads=2, depth=2)
        self.net = PromptEstimator(self.cfg, ["first", "second"])
        self.ids = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 1, 4, 2]])

    def test_prompt_isolated_scoring_and_restore(self):
        net = self.net.eval()
        y = self.ids[:, 2:]
        prior = net.log_rates(y)
        net.active = 1
        other = net.log_rates(y)
        self.assertFalse(torch.allclose(prior, other))
        copy = PromptEstimator.from_snapshot(
            dict(**net.snapshot(), prompts=net.prompts), "first"
        )
        torch.testing.assert_close(copy.log_rates(y), prior)
        # A standard one-prompt checkpoint never acquires the new offset table.
        single = Estimator(self.cfg)
        restored = Estimator.restore(single.snapshot())
        torch.testing.assert_close(restored.log_rates(y), single.log_rates(y))

    def test_shared_public_scorer_requires_matching_prompt(self):
        net = self.net.eval()
        settings = dict(task="sampled50", prompts=net.prompts)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            snapshot = dict(
                **net.snapshot(), prompts=net.prompts, settings=settings, step=42
            )
            torch.save(snapshot, path)
            for pid in (None, "unknown"):
                with self.assertRaisesRegex(ValueError, "--prompt"):
                    score(path, [3], prompt=pid)
            row = self.ids[:1]
            for i, pid in enumerate(net.prompts):
                net.active = i
                y = net.log_rates(row[:, 2:])[0]
                x = joint_factors(net, row)[0]
                result = score(path, row[0].tolist(), True, prompt=pid)
                self.assertEqual(result["prompt_id"], pid)
                self.assertAlmostEqual(result["log_joint_rate"], float(y[-1] + x.sum()))
                self.assertEqual(
                    score(path, [3], prompt=pid)["log_prefix_rates"], [float(y[0])]
                )
            snapshot["prompts"] = net.prompts[::-1]
            torch.save(snapshot, path)
            with self.assertRaisesRegex(ValueError, "order"):
                score(path, [3], prompt=net.prompts[0])

    def test_monitor_restores_prompt_and_audits_published_rows(self):
        base, a = tiny()
        _, b = tiny()
        prompts = ["a", "b"]
        a["meta"]["prompt_id"], b["meta"]["prompt_id"] = prompts
        net = PromptEstimator(base.cfg, prompts)
        with self.assertRaisesRegex(ValueError, "order"):
            monitor(net, [b, a])
        _, points = monitor(net, [a, b])
        self.assertTrue(net.training)
        self.assertEqual(net.active, 0)
        rates = {}
        package_rates(rates, 1, 1, points)
        panel = rates["dev"]
        extra = panel["extended"]
        self.assertEqual(len(extra["events"]), len(extra["scores"]["1"]))
        for pid, summary, _ in points["dev"]:
            rows = [e for e in extra["events"] if e[3] == pid]
            for k in (4, 5, 6):
                self.assertEqual(sum(e[1] for e in rows if len(e[0]) == k), summary["draws"])
            self.assertTrue(all(e[4] == summary["draws"] for e in rows))

        def checked():
            return prompt_panels(panel, prompts, [1], "dev", dict(a=a, b=b))

        self.assertEqual(checked()["a"]["scores"]["1"], points["dev"][0][2])
        panel["events"][0][-1] += 1
        with self.assertRaisesRegex(ValueError, "denominator"):
            checked()
        panel["events"][0][-1] -= 1
        panel["events"][0][2] += 1
        with self.assertRaisesRegex(ValueError, "frequency"):
            checked()
        # A missing score in one prompt can be offset by an extra in another.
        points["dev"][1][2].append(points["dev"][0][2].pop())
        with self.assertRaisesRegex(ValueError, "mismatched prompt"):
            package_rates({}, 1, 1, points)

    def test_no_leakage_or_cross_prompt_gradient(self):
        hidden = torch.tensor(
            [[False, True, True, False, True], [True, False, False, True, False]]
        )
        tape = torch.randn(2, 2, 4, 7)
        histories = torch.tensor([[1, 3, 2, 1], [2, 4, 1, 2]])
        poisoned = tape.masked_fill(
            (hidden[:, :4].cumsum(1) > 0)[:, None, :, None], torch.nan
        )
        net = self.net
        torch.testing.assert_close(
            net(self.ids, hidden, tape, histories),
            net(self.ids.masked_fill(hidden, -1), hidden, poisoned, histories),
        )
        net.loss(self.ids, hidden, tape, histories).backward()
        self.assertTrue(net.offsets.grad[0].abs().sum() > 0)
        self.assertEqual(int(net.offsets.grad[1].count_nonzero()), 0)
        for stack in (net.fwd, net.bwd):
            self.assertTrue(stack.blocks[0].native.kv.weight.grad.abs().sum() > 0)

    def test_same_prefix_retains_distinct_prompt_denominators(self):
        rates = {}
        panels = [
            ("first", dict(draws=10, events=[[[3], 4, 8]]), [-1.0]),
            ("second", dict(draws=27, events=[[[3], 10, 0]]), [-5.0]),
        ]
        package_rates(rates, 1, 1, {"test": panels})
        package_rates(rates, 128, 1, {"test": panels})
        self.assertEqual(rates["test"]["draws"], 37)
        self.assertEqual(
            rates["test"]["events"],
            [[[3], 4, 8, "first", 10], [[3], 10, 0, "second", 27]],
        )
        self.assertEqual(rates["test"]["scores"]["128"], [-1.0, -5.0])
        with self.assertRaises(ValueError):
            package_rates(rates, 256, 1, {"test": panels[::-1]})
