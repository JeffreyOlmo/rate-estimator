"""Checks for the counterfactual evaluation and opt-in exchange normalization."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from .conditioning import (
    common_prefix_tv,
    distribution,
    forward_panel,
    layer_profile,
    matched_dev,
    normalize_sources,
    subset_panel,
)
from .model import Config, Estimator, Vocabulary, masks
from .sampled_eval import validation_panel
from .train import fit


class ConditioningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2027)
        self.cfg = Config(2, 6, 31, 5, 3, width=8, heads=2, depth=3)
        self.rows = torch.randint(31, (32, 8))
        self.model = Estimator(self.cfg).eval()

    def test_matched_dev_holds_target_fixed_and_subtracts_parent(self):
        panel = dict(
            events=[
                [[1], 3, 0, "a", 4],
                [[2], 1, 0, "a", 4],
                [[1, 3], 3, 0, "a", 4],
                [[2, 3], 1, 0, "a", 4],
                [[1], 2, 0, "b", 2],
                [[1, 3], 2, 0, "b", 2],
            ],
            scores={"7": [-2.0, -1.0, -3.0, -4.0, -4.0, -6.0]},
        )
        result = matched_dev(panel, 7)
        self.assertAlmostEqual(result[1]["prompt_gain"], (3 * 2 - 2 * 2) / 5)
        # Only a's first prefix has both alternatives. Its conditional log
        # probability is -1 versus -2 after swapping prompts and -3 after
        # changing the first output token within the same prompt.
        self.assertEqual(result[2]["draws"], 3)
        self.assertEqual(result[2]["events"], 1)
        self.assertEqual(result[2]["prompt_gain"], 1.0)
        self.assertEqual(result[2]["prefix_gain"], 2.0)
        self.assertEqual(result[2]["prefix_abs_change"], 2.0)

    def test_full_vocabulary_and_tv(self):
        head = Vocabulary(8, 517)
        state = torch.randn(2, 8)
        ids = torch.arange(517).expand(2, -1)
        reference = head.logp(state[:, None].expand(2, 517, 8), ids).exp()
        torch.testing.assert_close(distribution(head, state).float(), reference)
        rows = self.rows[:2].clone()
        rows[0, 2:] = 1
        rows[1, 2:] = 2
        results = common_prefix_tv(self.model, rows)
        self.assertEqual(len(results), 2)
        for pair in results:
            self.assertEqual(pair["sample_tv"], 1)
            self.assertTrue(0 < pair["model_tv"] < 1)

    def test_actual_panel_and_shuffling(self):
        scores = forward_panel(self.model, self.rows)
        self.assertAlmostEqual(
            scores["nll"], validation_panel(self.model, self.rows), places=5
        )
        identical = self.rows[:1].expand_as(self.rows)
        for panel in (forward_panel, subset_panel):
            self.assertAlmostEqual(panel(self.model, identical)["mean_abs_delta"], 0)
            self.assertGreater(panel(self.model, self.rows)["mean_abs_delta"], 0)
        profile = layer_profile(self.model, self.rows)
        self.assertEqual(len(profile), self.cfg.depth + 1)
        self.assertEqual(profile[0]["context"], 0)
        self.assertGreater(profile[-1]["readout_context"], 0)

    def test_intervention_matches_training_option(self):
        cfg = replace(self.cfg, normalize_exchange=True)
        new = Estimator(cfg)
        new.load_state_dict(self.model.state_dict(), strict=True)
        hidden = masks(cfg, len(self.rows), torch.Generator().manual_seed(45))
        tape = torch.randn(len(self.rows), 3, 8, 5)
        peer = self.rows[:, :4]
        args = self.rows, hidden, tape, peer
        original = self.model(*args)
        with normalize_sources(self.model):
            torch.testing.assert_close(new(*args), self.model(*args))
        for part in ("keys", "values"):
            with normalize_sources(self.model, part):
                self.assertFalse(torch.allclose(self.model(*args), original))
        torch.testing.assert_close(self.model(*args), original)
        masked = tape.masked_fill((hidden.cumsum(1) > 0)[:, None, :, None], torch.nan)
        torch.testing.assert_close(
            new(*args), new(self.rows.masked_fill(hidden, -1), hidden, masked, peer)
        )
        new.loss(*args).backward()
        for stack in (new.fwd, new.bwd):
            for block in stack.blocks:
                self.assertGreater(float(block.exchange.kv.weight.grad.norm()), 0)
        old = self.model.snapshot()
        del old["config"]["normalize_exchange"]
        torch.testing.assert_close(Estimator.restore(old)(*args), original)
        torch.testing.assert_close(Estimator.restore(new.snapshot())(*args), new(*args))

    def test_resume_uses_saved_option(self):
        indices = torch.arange(32).view(4, 8)
        parts = {
            name: torch.stack((ix, ix), 1)
            for name, ix in zip(
                ("train", "dev", "test", "discovery"), indices, strict=True
            )
        }
        bank = dict(
            tokens=self.rows,
            splits=parts,
            tape=torch.randn(32, 3, 8, 5),
            meta=dict(n=2, m=6, vocab=31),
        )
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            args = (4, 0.00015, 3, 17, "permutation", False, "cpu", 1)
            fit(bank, d / "full", 2, *args, width=8, normalize_exchange=True)
            fit(bank, d / "start", 1, *args, width=8, normalize_exchange=True)
            saved = d / "start/last.pt"
            fit(bank, d / "resumed", 2, *args, width=8, resume_from=saved)
            full, resumed = [
                torch.load(d / k / "last.pt", weights_only=True)
                for k in ("full", "resumed")
            ]
            self.assertTrue(resumed["settings"]["normalize_exchange"])
            torch.testing.assert_close(
                full["weights"], resumed["weights"], rtol=0, atol=0
            )
            with self.assertRaisesRegex(ValueError, "exchange normalization"):
                fit(
                    bank,
                    d / "bad",
                    2,
                    *args,
                    width=8,
                    resume_from=saved,
                    normalize_exchange=False,
                )
