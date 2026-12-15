"""Packed replay must preserve the three receivers, prefix safety and gradients."""

from copy import deepcopy
import unittest

import torch

from .model import Config, PackedTape
from .multiprompt import PromptEstimator, make_backward, sample
from .training_speed import GraphStep, static_loss


class SpeedTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(747)
        self.cfg = Config(2, 4, 519, 7, 4, depth=2, heads=2, width=8)
        self.net = PromptEstimator(self.cfg, ["a", "b"]).double()
        self.mask = torch.tensor(
            [
                [1, 0, 0, 1, 1, 0],
                [0, 1, 0, 0, 1, 1],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 1, 0],
            ],
            dtype=torch.bool,
        )
        self.idx = torch.tensor([0, 1, 2, 3])
        self.bank = dict(
            tokens=torch.randint(519, (8, 6)),
            cache=torch.randn(21, 4, 7).half(),
            lookup=torch.arange(1, 21).view(4, 5),
            draw=torch.Generator().manual_seed(19),
            splits={
                "train": torch.arange(4)[:, None].expand(-1, 2),
                "discovery": torch.arange(4, 8)[:, None].expand(-1, 2),
            },
            batch_size=4,
            mask_plan=dict(hidden=self.mask, index=self.idx, cursor=0),
        )
        self.bank["cache"][0].fill_(float("nan"))

    def get(self, engine):
        return sample(deepcopy(self.bank), self.cfg, engine, device="cpu")

    def test_packed_same_states_loss_and_every_gradient(self):
        model = self.net
        model.active = 1
        dense = self.get("dense")
        values = model(*dense)
        loss = model.loss(*dense)
        gradients = torch.autograd.grad(loss, tuple(model.parameters()))
        for mode in ["packed", "graph"]:
            data = self.get(mode)
            self.assertEqual(data[2].states.size(0), 8)
            for k in (0, 1, 3):
                self.assertTrue(torch.equal(data[k], dense[k]))
            for peers in (None, data[3]):
                torch.testing.assert_close(
                    model(*data[:3], peers), model(*dense[:3], peers)
                )
            if mode == "graph":
                model.active = torch.tensor([1])
            torch.testing.assert_close(model(*data), values)
            compact = (
                static_loss(model, *data) if mode == "graph" else model.loss(*data)
            )
            torch.testing.assert_close(loss, compact)
            grads = torch.autograd.grad(compact, tuple(model.parameters()))
            torch.testing.assert_close(grads, gradients, rtol=1e-8, atol=1e-10)

    def test_masked_padding_is_inert(self):
        ids, hidden, tape, history = self.get("graph")
        n = len(tape.slots)
        dead = (hidden[:, :-1].cumsum(1) > 0).flatten().nonzero().flatten()
        poison = tape.states.new_full((len(dead), 4, 7), float("nan"))
        states = torch.cat([tape.states, poison]).requires_grad_()
        dirty = PackedTape(states, torch.cat([tape.slots, dead]), 4, 5)
        expected = self.net(ids, hidden, tape, history)
        actual = self.net(ids.masked_fill(hidden, -1), hidden, dirty, history)
        torch.testing.assert_close(expected, actual)
        static_loss(self.net, ids, hidden, dirty, history).backward()
        self.assertTrue(states.grad.isfinite().all())
        self.assertEqual(int(states.grad[n:].count_nonzero()), 0)
        self.assertGreater(int(states.grad[:n].count_nonzero()), 0)

    def test_training_and_resume_dispatch_keep_draws_and_updates(self):
        with self.assertRaisesRegex(ValueError, "Unknown training engine"):
            make_backward(self.net, "unknown")
        a, b = [deepcopy(self.bank) for _ in range(2)]
        for bank in (a, b):
            bank["mask_plan"]["index"] = self.idx.repeat(2)
            bank["mask_plan"]["hidden"] = torch.cat([self.mask, self.mask.roll(1, 0)])
        original = self.net
        packed = deepcopy(original)
        updates = [make_backward(original, "dense"), make_backward(packed, "packed")]
        opts = [
            torch.optim.AdamW(net.parameters(), lr=1e-4) for net in (original, packed)
        ]
        for pid in (1, 0):
            original.active = packed.active = pid
            base = updates[0](*sample(a, self.cfg, "dense", "cpu"))
            fast = updates[1](*sample(b, self.cfg, "packed", "cpu"))
            torch.testing.assert_close(base, fast)
            for opt in opts:
                opt.step()
            torch.testing.assert_close(original.state_dict(), packed.state_dict())
            self.assertTrue(torch.equal(a["draw"].get_state(), b["draw"].get_state()))
            self.assertEqual(a["mask_plan"]["cursor"], b["mask_plan"]["cursor"])

    def test_missing_replay_and_native_free_batches(self):
        self.bank["lookup"][2, 1] = 0
        with self.assertRaisesRegex(ValueError, "Missing planned"):
            self.get("packed")
        self.mask[:, 0] = True
        for mode in ("dense", "packed", "graph"):
            self.assertIsNone(self.get(mode)[2])
        loss, norm = GraphStep(self.net).backward(*self.get("graph"))
        self.assertTrue(torch.isfinite(loss + norm))
        self.assertIsNone(self.net.bwd.blocks[0].native.kv.weight.grad)

    def test_graph_falls_back_without_truncating_long_batches(self):
        runner = GraphStep(self.net, capacity=3)
        loss, norm = runner.backward(*self.get("graph"))
        torch.testing.assert_close(loss, self.net.loss(*self.get("dense")))
        self.assertTrue(torch.isfinite(norm))
        self.assertIsNone(runner.graph)

    def test_mixed_precision_changes_prompt_and_preserves_fp32_parameters(self):
        net = self.net.float()
        batch = self.get("graph-bf16")
        for prompt in (0, 1, 0):
            net.active = torch.tensor([prompt])
            net.zero_grad(set_to_none=True)
            loss = static_loss(net, *batch, bf16=True)
            loss.backward()
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(int(net.offsets.grad.norm(dim=1).argmax()), prompt)
            self.assertEqual(int(net.offsets.grad[1 - prompt].count_nonzero()), 0)
            for p in net.parameters():
                self.assertEqual(p.dtype, torch.float32)
                self.assertTrue(p.grad.isfinite().all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires a GPU")
    def test_capture_tracks_updated_weights_masks_and_prompts(self):
        net = self.net.float().cuda()
        reference = deepcopy(net)
        opt, ref = [
            torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
            for m in (net, reference)
        ]
        runner = GraphStep(net, capacity=15)
        for prompt in (0, 1, 0):
            self.mask[:] = self.mask.roll(1, 0)
            net.active = reference.active = prompt
            data = sample(deepcopy(self.bank), self.cfg, "graph")
            dense = sample(deepcopy(self.bank), self.cfg, "dense")
            loss, norm = runner.backward(*data)
            ref.zero_grad(set_to_none=True)
            expected = reference.loss(*dense)
            expected.backward()
            refnorm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
            torch.testing.assert_close(loss, expected, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(norm, refnorm, rtol=1e-4, atol=1e-5)
            for p, q in zip(net.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad, rtol=1e-3, atol=1e-5)
            opt.step()
            ref.step()
