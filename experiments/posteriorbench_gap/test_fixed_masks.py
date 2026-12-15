"""Exact shuffled visits and activation coverage for the 64-mask fit."""

import unittest

import torch

from .fixed_masks import interleave, make_plan, next_batch
from .model import random_subset


def bank(n):
    # Identical token content must not collapse distinct source records.
    idx = 2 * torch.arange(n) + 1
    return dict(
        tokens=torch.zeros((2 * n, 50), dtype=torch.long),
        splits={"train": torch.stack((100 + idx, idx), dim=1)},
    )


class FixedMaskTests(unittest.TestCase):
    def test_exact_coverage_and_independent_masks(self):
        data = bank(67)
        plan = make_plan(data, 600)
        ids = plan["index"].reshape(64, 67)
        gold = data["splits"]["train"][:, 1]
        self.assertTrue((ids.sort(1).values == gold[None]).all())
        self.assertEqual(plan["audit"]["targets"], int(plan["hidden"].sum()))
        self.assertEqual(plan["audit"]["min_masks"], 64)
        self.assertEqual(plan["audit"]["max_masks"], 64)
        g = torch.Generator().manual_seed(602)
        for block in plan["hidden"].split(4096):
            self.assertTrue(torch.equal(block, random_subset(len(block), 50, g)))
        self.assertEqual(plan["audit"], make_plan(data, 600)["audit"])
        self.assertNotEqual(plan["audit"], make_plan(data, 601)["audit"])

    def test_native_plan_includes_every_visible_prefix(self):
        data = bank(9)
        plan = make_plan(data, 93)
        self.assertFalse(plan["limits"][::2].any())
        for row in data["splits"]["train"][:, 1]:
            selected = plan["hidden"][plan["index"] == row]
            lengths = selected.long().argmax(1)
            self.assertEqual(int(plan["limits"][row]), int(lengths.max()))

    def test_prompt_batches_and_cursor_replay(self):
        plans = [make_plan(bank(n), 101+i) for i, n in enumerate((4, 13, 7))]
        order = interleave(plans, 64, 98)
        self.assertEqual(len(order), 24)
        self.assertEqual(order, interleave(plans, 64, 98))
        for i in order:
            p = plans[i]
            start = p["cursor"]
            expected = next_batch(p, 64)
            p["cursor"] = start
            actual = next_batch(p, 64)
            torch.testing.assert_close(expected, actual)
        for p in plans:
            self.assertEqual(p["cursor"], len(p["index"]))
            with self.assertRaises(RuntimeError):
                next_batch(p, 64)
        with self.assertRaises(ValueError):
            interleave(plans, 63, 3)
