"""Checks of the random reveal objective. These tests never launch a training run."""

from itertools import permutations
from math import comb, factorial
import unittest

import torch

from .model import Attention, Config, Estimator, masks, random_subset
from .sampled import exposures, prefix_representatives


class RandomMaskTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.seed = 7122
        self.g = torch.Generator().manual_seed(self.seed)
        self.cfg = Config(2, 3, 17, 8, 2, depth=2, heads=2, width=8)

    def test_count_and_subset_distribution(self):
        hidden = random_subset(40000, 4, self.g)
        hist = (hidden.long() @ (2 ** torch.arange(4))).bincount(minlength=16)
        self.assertEqual(hist[0].item(), 0)
        for label, count in enumerate(hist[1:], 1):
            p = 1 / (4 * comb(4, label.bit_count()))
            self.assertLess(
                abs(count.item() - len(hidden) * p),
                6 * (len(hidden) * p * (1 - p)) ** 0.5,
            )
        self.assertTrue(random_subset(12, 1, self.g).all())

    def test_prefix_representatives(self):
        rows = torch.tensor(
            [
                [3, 4, 1, 2, 8],
                [3, 4, 1, 2, 5],
                [3, 4, 1, 4, 5],
                [3, 4, 5, 4, 6],
                [3, 4, 1, 2, 9],
                [3, 4, 5, 4, 6],
            ]
        )
        lengths = torch.tensor([4, 5, 5, 2, 3, 4])
        owners = prefix_representatives(rows, lengths)
        self.assertEqual(owners, {0: 1, 1: 1, 2: 2, 4: 1, 5: 5})
        for i, owner in owners.items():
            self.assertGreaterEqual(int(lengths[owner]), int(lengths[i]))
            torch.testing.assert_close(rows[i, : lengths[i]], rows[owner, : lengths[i]])

    def test_attention_no_permitted_keys(self):
        block = Attention(self.cfg, 8)
        query = torch.randn(2, 5, 8, requires_grad=True)
        source = torch.randn(2, 2, 8, requires_grad=True)
        allowed = torch.zeros(2, 1, 5, 2, dtype=torch.bool)
        allowed[0, 0, 0, :] = True
        out = block(query, source, allowed)
        self.assertEqual(out[0, 1:].count_nonzero().item(), 0)
        self.assertEqual(out[1].count_nonzero().item(), 0)
        out.sum().backward()
        for x in (query, source, *block.parameters()):
            self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(source.grad[1].count_nonzero().item(), 0)

    def test_default_is_pure_random_and_can_hide_both_copies(self):
        a = masks(self.cfg, 8192, torch.Generator().manual_seed(3))
        b = random_subset(8192, self.cfg.length, torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(a, b) and a.any(1).all())
        # All X and both copies of A are masked. Only B is visible.
        shortcut = torch.tensor([1, 1, 1, 0, 1])
        self.assertTrue((a == shortcut).all(1).any())
        original = masks(self.cfg, 8192, self.g, mode="mixed")
        self.assertFalse((original == shortcut).all(1).any())

    @torch.no_grad()
    def test_backward_reads_only_safe_same_or_later_subject_positions(self):
        model = Estimator(self.cfg).eval()
        ids = torch.tensor([[1, 2, 7, 4, 7]])
        mask = torch.tensor([[False, False, True, False, True]])
        tape = torch.randn(1, 2, 5, 8)
        reads = []

        def capture(module, args):
            reads.append((args[1], args[2]))

        hooks = [
            block.native.register_forward_pre_hook(capture)
            for block in model.bwd.blocks
        ]
        try:
            model(ids, mask, tape)
        finally:
            for hook in hooks:
                hook.remove()
        expected = torch.zeros(5, 5, dtype=torch.bool)
        expected[0, :2] = True
        expected[1, 1] = True
        self.assertEqual(len(reads), 2)
        for t, (source, allowed) in enumerate(reads):
            torch.testing.assert_close(allowed[0, 0], expected)
            wanted = torch.nn.functional.layer_norm(tape[:, 1 - t, :2], (8,))
            torch.testing.assert_close(source[:, :2], wanted)
            self.assertEqual(source[:, 2:].count_nonzero().item(), 0)

    @torch.no_grad()
    def test_permutation_identity_and_noncontiguous_visibility(self):
        torch.manual_seed(517)
        model = Estimator(self.cfg).eval()
        length = self.cfg.length
        pos = torch.arange(length)
        hidden = (torch.arange(1, 2**length)[:, None] & (2**pos)) != 0
        ids = torch.tensor([[1, 4, 7, 2, 7]]).expand(len(hidden), -1)
        tape = torch.randn(len(hidden), 2, length, 8)
        history = torch.randint(0, 17, (len(hidden), 4))
        out = model(ids, hidden, tape, history)
        poisoned = tape.masked_fill((hidden.cumsum(1) > 0)[:, None, :, None], torch.nan)
        torch.testing.assert_close(
            out, model(ids.masked_fill(hidden, -1), hidden, poisoned, history)
        )
        terms = -model.head.logp(out[-len(hidden) :], ids).double()
        h = hidden.sum(1)
        weights = torch.tensor(
            [1 / (length * comb(length, n)) for n in h.tolist()], dtype=torch.double
        )
        loss = weights @ ((terms * hidden).sum(1) / h)
        ordered = 0.0
        for permutation in permutations(range(length)):
            key = 2**length - 1
            for j in permutation:
                ordered += float(terms[key - 1, j])
                key -= 2**j
        self.assertAlmostEqual(
            loss.item(), ordered / (factorial(length) * length), places=10
        )

    def test_sparse_replay_matches_each_sampler(self):
        bank = dict(
            tokens=torch.zeros(16, 50, dtype=torch.long),
            splits={
                "train": torch.arange(24).view(12, 2) // 2,
                "discovery": torch.zeros(4, 2),
            },
            meta={"n": 2, "m": 48, "vocab": 17},
        )
        cfg = Config(2, 48, 17, 8, 2, depth=2)
        for mode in ("permutation", "mixed", "scoring"):
            plan = exposures(bank, 96, 4, self.seed, mode)
            draw = torch.Generator().manual_seed(self.seed + 1)
            maskgen = torch.Generator().manual_seed(self.seed + 2)
            actual = torch.zeros(16, dtype=torch.long)
            for step in range(96):
                ix = torch.randint(12, (4,), generator=draw)
                torch.randint(4, (4, 2), generator=draw)
                mask = masks(cfg, 4, maskgen, mode=mode)
                for i, row in zip(ix.tolist(), mask.tolist(), strict=True):
                    actual[i] = max(actual[i].item(), row.index(True))
            torch.testing.assert_close(actual, plan)
