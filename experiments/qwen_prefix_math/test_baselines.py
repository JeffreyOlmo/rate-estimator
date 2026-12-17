"""Tiny CPU checks of whole-path RLOO, observed sampling and paired inference."""

import json
from unittest import TestCase, main
from unittest.mock import patch

import torch

from . import baselines as b
from . import compute
from .subject import Subject
from .test_subject import _SumLM


class BaselinesTest(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(944)
        self.subject = Subject(_SumLM(), rank=3)
        self.x = torch.tensor([[1, 2], [3, 4]])
        self.y = torch.tensor([2, 1])
        self.rng = torch.Generator().manual_seed(4133)
        self.cue, self.options = [3, 7], [1, 2, 3, 4]

    def batch(self):
        return self.subject.generate(
            self.x, 3, self.rng, self.cue, self.options, repeats=4
        )

    def update(self, opt, batch):
        with patch.object(self.subject, "generate", return_value=batch):
            return b.rl_step(
                self.subject, opt, self.x, self.y, 3, self.rng, self.cue, self.options
            )

    def test_complete_score_and_cost(self):
        # Three hits in the first group, none in the second. Compute an
        # independent reference gradient by recomputing every causal state.
        actions = torch.tensor([2, 2, 3, 2, 0, 0, 3, 2])
        with patch.object(
            self.subject, "_draw", side_effect=[torch.arange(8)] * 3 + [actions]
        ):
            batch = self.batch()
        params = tuple(self.subject.adapter.parameters())
        saved = [p.detach().clone() for p in params]
        table = self.subject.table.detach().clone()
        states = self.subject.base(batch.ids[:, :-1])
        lp = self.subject.logits(states[:, 1:4]).log_softmax(-1)
        score = lp.gather(2, batch.reasoning[:, :, None]).sum((1, 2))
        last = self.subject.logits(states[:, -1], batch.choices).log_softmax(-1)
        score = score + last[torch.arange(8), actions]
        loss = -(score[0] / 3 + score[1] / 3 - score[2] + score[3] / 3) / 8
        expected = torch.autograd.grad(loss, params)
        norm = torch.cat([g.flatten() for g in expected]).norm()
        opt = torch.optim.SGD(params, lr=0.1)
        with patch.object(self.subject.lm, "forward", side_effect=AssertionError):
            stats = self.update(opt, batch)
        self.assertEqual(stats["informative"], 1)
        self.assertFalse(stats["skipped"])
        self.assertEqual((stats["draws"], stats["hits"]), (8, 3))
        self.assertAlmostEqual(stats["loss"], loss.item(), places=5)
        self.assertAlmostEqual(stats["grad_norm"], norm.item(), places=5)
        factor = min(1.0, 1.0 / (norm.item() + 1e-6))
        for p, original, g in zip(params, saved, expected):
            torch.testing.assert_close(p, original - 0.1 * factor * g)
        torch.testing.assert_close(self.subject.table, table)
        self.assertEqual(
            stats["flops"],
            compute.generate(2, 2, 3, 2, 4, 3, 4, fallback=True)
            + compute.replay(8, 3, 3, 4, chunk=128),
        )
        json.dumps(stats, allow_nan=False)

    def test_constant_rewards_skip_adam_and_replay(self):
        opt = torch.optim.AdamW(self.subject.adapter.parameters())
        batch = self.batch()
        batch.actions[:] = torch.tensor([2, 2, 0, 1, 0, 1, 0, 1])
        self.update(opt, batch)
        saved = [p.detach().clone() for p in self.subject.adapter.parameters()]
        batch.actions[:] = torch.tensor([2, 2, 2, 2, 0, 0, 0, 0])
        with (
            patch.object(opt, "step", side_effect=AssertionError),
            patch.object(self.subject, "replay", side_effect=AssertionError),
        ):
            stats = self.update(opt, batch)
        self.assertTrue(stats["skipped"])
        self.assertEqual(stats["hits"], 4)
        self.assertEqual(stats["replay_flops"], 0)
        self.assertEqual(stats["flops"], stats["generation_flops"])
        for p, original in zip(self.subject.adapter.parameters(), saved):
            torch.testing.assert_close(p, original)

    def test_observed_votes_and_probabilities(self):
        samples = torch.tensor([[2, 0, 1, 3], [1, 1, 2, 2], [3, 3, 3, 0]])
        y = torch.tensor([2, 1, 0])
        probs = torch.tensor([0.1, 0.2, 0.3, 0.4]).expand(3, 4, 4)
        rows = b.per_problem(samples, y, probs)
        self.assertEqual(rows["majority@4"].tolist(), [0.25, 0.5, 0])
        self.assertEqual(rows["pass@2"].tolist(), [0.5, 0.5, 0.5])
        self.assertEqual(rows["majority@2"].tolist(), [0.25, 0.5, 0.25])
        stats = b.summarize(samples, y, probs)
        self.assertEqual(stats["single"], 1 / 3)
        self.assertEqual(stats["majority@1"], stats["pass@1"])
        self.assertAlmostEqual(stats["expected"], 0.2)
        self.assertEqual(stats["pass@4"], 1)
        self.assertEqual(b.summarize(samples[:, :3], y)["k"], 3)
        self.assertIn("majority@3", b.summarize(samples[:, :3], y))
        with self.assertRaises(ValueError):
            b.summarize(samples, y, probs * 2)
        json.dumps(stats, allow_nan=False)

    def test_pairs_stay_together(self):
        a = torch.tensor([0.5, 0.25, 1.0, 0.75])
        result = b.paired(a, a - 0.25, draws=32)
        self.assertEqual([result[k] for k in ("low", "delta", "high")], [0.25] * 3)
        self.assertEqual(b.paired(a, a.flip(0)), b.paired(a, a.flip(0)))
        with self.assertRaises(ValueError):
            b.paired(a[None], a[None])


if __name__ == "__main__":
    main()
