"""Checks for high-precision clipping and same-minibatch recovery."""
import unittest
from unittest.mock import patch

import torch

from .model import backward_and_clip, clip_unit_norm, Config, Estimator
from .multiprompt import plan_block
from .sampled import exposures
from .test_fixed_masks import bank
from .test_sampled import tiny


class ContinuationTests(unittest.TestCase):
    def test_continue_and_renew_plans(self):
        prompts = [bank(8), bank(5)]
        order, offset, seed = plan_block(prompts, 0)
        old = [b["mask_plan"]["audit"] for b in prompts]
        self.assertEqual(len(order), 13)
        self.assertEqual(offset, 0)
        self.assertEqual(plan_block(prompts, 6), (order, 6, seed))
        for i, b in enumerate(prompts):
            self.assertEqual(b["mask_plan"]["cursor"], order[:6].count(i)*64)
            self.assertEqual(b["mask_plan"]["audit"], old[i])
        _, offset, new_seed = plan_block(prompts, len(order))
        self.assertEqual(offset, 0)
        self.assertNotEqual(seed, new_seed)
        for i, b in enumerate(prompts):
            self.assertNotEqual(b["mask_plan"]["audit"], old[i])
            self.assertEqual(b["mask_plan"]["cursor"], 0)
            self.assertEqual(b["mask_plan"]["audit"]["min_masks"], 64)

    def test_incremental_replay(self):
        from .model import masks
        model, data = tiny()
        draw = torch.Generator().manual_seed(101)
        mg = torch.Generator().manual_seed(102)
        for _ in range(10):
            torch.randint(8, (4,), generator=draw)
            torch.randint(8, (4,2), generator=draw)
            masks(model.cfg, 4, mg)
        saved = dict(step=10, draw=draw.get_state(), masks=mg.get_state())
        part = exposures(data, 10, 4, 100)
        end = exposures(data, 25, 4, 100, resume=saved)
        torch.testing.assert_close(torch.maximum(part, end), exposures(data, 25, 4, 100))

    def test_norm_overflow(self):
        net = torch.nn.Linear(2, 1, bias=False)
        net.weight.grad = torch.tensor([[3e24, 4e24]])
        norm = clip_unit_norm(net)
        self.assertAlmostEqual(float(norm)/1e24, 5., places=5)
        torch.testing.assert_close(net.weight.grad, torch.tensor([[.6, .8]]))
        net.weight.grad.fill_(float("nan"))
        with self.assertRaises(RuntimeError):
            clip_unit_norm(net)

    def test_retry(self):
        cfg = Config(2, 2, 19, 8, 2, width=8, depth=2)
        model = Estimator(cfg)
        ids = torch.randint(19, (2,4))
        hidden = torch.tensor([[False,True,False,True],[False,False,True,False]])
        tape = torch.randn(2, 2, 4, 8).half()
        peers = torch.randint(19, (2,4))
        with patch(__package__+".model.clip_unit_norm", side_effect=[
                RuntimeError("non-finite"), torch.tensor(1.)]):
            loss, _ = backward_and_clip(model, ids, hidden, tape, peers)
        self.assertEqual(loss.dtype, torch.float64)
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(g.isfinite().all() and g.dtype==torch.float32 for g in grads))
