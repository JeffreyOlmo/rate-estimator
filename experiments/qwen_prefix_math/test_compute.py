"""Verify the accounting without loading Qwen or generating any real data."""

import unittest
from unittest.mock import patch

import torch
from torch.utils.flop_counter import FlopCounterMode

from . import compute
from .subject import Subject
from .test_subject import _SumLM


class ComputeTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(753)

    def test_body(self):
        # Independently expand the shapes of the projection matrices.
        mlp = 24 * 3 * 1024 * 3584
        full = 6 * (1024 * (4096 + 512 + 512 + 2048) + 2 * 2048 * 13)
        linear = 18 * (
            1024 * (6144 + 2048 + 16 + 16 + 2048) + 6144 * 4 + 3 * 16 * 128 * 128
        )
        self.assertEqual(compute.body(3, 4, 9), 2 * 3 * 4 * (mlp + full + linear + 96))
        self.assertEqual(compute.adapter(2, 3), 2 * 2 * 1024 * 3 * 5)
        # A fresh short window uses the 64-padded chunk fallback, whereas
        # a one-token cached call only adds one unused convolution output.
        self.assertGreater(compute.body(1, 2, fallback=True), compute.body(1, 2))
        self.assertEqual(
            compute.body(1, 1, 7, fallback=True) - compute.body(1, 1, 7),
            2 * 18 * 6144 * 4,
        )
        self.assertGreater(
            compute.body(1, 65, fallback=True) - compute.body(1, 64, fallback=True),
            compute.body(1, 64, fallback=True) - compute.body(1, 63, fallback=True),
        )

    def test_live_calls_repeats_and_checkpointed_replay(self):
        # _SumLM has no matmuls, so profiling measures the actual adapter,
        # final projection and backward. Add the body bill per observed call.
        with patch.multiple(compute, WIDTH=8, VOCAB=31):
            for steps, cue, choices in (
                (0, 0, 4),
                (0, 2, 4),
                (1, 0, 4),
                (5, 2, 4),
                (3, 0, 0),
            ):
                with self.subTest(steps=steps, cue=cue, choices=choices):
                    subject = Subject(_SumLM(), rank=3)
                    with FlopCounterMode(display=False) as counter:
                        batch = subject.generate(
                            torch.ones(2, 9, dtype=torch.long),
                            steps,
                            torch.Generator().manual_seed(51),
                            list(range(cue)),
                            list(range(choices)) or None,
                            repeats=3,
                        )
                    for fallback in (False, True):
                        past = 0
                        total = counter.get_total_flops()
                        for rows, length in subject.lm.calls:
                            total += compute.body(rows, length, past, fallback=fallback)
                            past += length
                        self.assertEqual(
                            total,
                            compute.generate(
                                2, 9, steps, cue, 3, 3, choices, fallback=fallback
                            ),
                        )
                    subject.lm.calls.clear()
                    for chunk in (4, 128):
                        subject.zero_grad(set_to_none=True)
                        with FlopCounterMode(display=False) as counter:
                            loss = -subject.replay(batch, chunk).sum()
                            forward = counter.get_total_flops()
                            loss.backward()
                        self.assertEqual(
                            forward,
                            compute.replay(6, steps, 3, choices, chunk, backward=False),
                        )
                        self.assertEqual(
                            counter.get_total_flops(),
                            compute.replay(6, steps, 3, choices, chunk),
                        )
                    self.assertFalse(subject.lm.calls)

    def test_invalid(self):
        for kwargs in (
            dict(steps=0, choices=0),
            dict(steps=1, cue=2, choices=0),
            dict(steps=2, repeats=0),
            dict(steps=-1),
        ):
            with self.assertRaises(ValueError):
                compute.generate(2, 20, **kwargs)
        with self.assertRaises(ValueError):
            compute.replay(2, 2, chunk=0)
