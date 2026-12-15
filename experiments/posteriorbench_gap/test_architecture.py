"""Executable checks against bidirectional_gap_training.md, sections 2–4."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .audit import probe_masks
from .model import Attention, Config, Estimator
from .sampled import canonicalize_prefixes


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(109)
        torch.set_num_threads(1)
        self.cfg = Config(2, 3, 23, 7, 3, width=8, heads=2, depth=3)
        self.model = Estimator(self.cfg).eval()

    def test_legacy_checkpoint(self):
        pilot = Estimator(replace(self.cfg, mirror_native=False)).eval()
        snapshot = pilot.snapshot()
        del snapshot["config"]["mirror_native"]
        restored = Estimator.restore(snapshot)
        self.assertFalse(restored.cfg.mirror_native)
        self.check_reference(restored)

    def test_no_native_disables_both_stacks(self):
        model = Estimator(Config(2, 3, 23, 7, 3, depth=3, read_native=False))
        self.assertFalse(model.cfg.mirror_native)
        for stack in (model.fwd, model.bwd):
            self.assertTrue(all(block.native is None for block in stack.blocks))

    def test_default_mirrored_native_depth_and_safety(self):
        model = self.model
        self.assertTrue(model.cfg.mirror_native)
        self.check_reference(model)
        mask = probe_masks(2, 3)
        ids = torch.randint(self.cfg.vocab, mask.shape)
        tape = torch.randn(len(ids), 3, 5, 7)
        history = torch.randint(self.cfg.vocab, (len(ids), 4))
        model.loss(ids, mask, tape, history).backward()
        for block in model.bwd.blocks:
            self.assertGreater(float(block.native.kv.weight.grad.abs().sum()), 0)
        restored = Estimator.restore(model.snapshot())
        torch.testing.assert_close(restored(ids, mask, tape), model(ids, mask, tape))
        # Sparse, short tape and no tape must agree when X is hidden.
        scoring = mask[:, :2].all(1)
        torch.testing.assert_close(
            restored(ids[scoring], mask[scoring], tape[scoring, :, :2]),
            restored(ids[scoring], mask[scoring]),
        )

    def test_attention_and_gradients_against_explicit_heads(self):
        # Compute each head separately. Include queries with no legal keys and
        # batches with one key, where a softmax cannot train the query or key.
        def reference(layer, query, source, allowed=None):
            width = query.size(-1) // layer.heads
            keys, values = layer.kv(source).chunk(2, -1)
            outputs = []
            for q, k, v in zip(
                layer.q(query).split(width, -1),
                keys.split(width, -1),
                values.split(width, -1),
                strict=True,
            ):
                logits = (q @ k.transpose(-1, -2)) / width**0.5
                if allowed is not None:
                    mask = allowed[:, 0] if allowed.ndim == 4 else allowed
                    logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
                prob = logits.softmax(-1)
                if allowed is not None:
                    prob = prob.masked_fill(~mask, 0)
                outputs.append(prob @ v)
            return layer.out(torch.cat(outputs, -1))

        hidden = torch.tensor(
            [[1, 0, 0, 1, 0], [0, 1, 0, 0, 1], [0, 0, 0, 0, 1]], dtype=torch.bool
        )
        ids = torch.randint(23, hidden.shape)
        peers = torch.randint(23, (3, 4))
        tape = torch.randn(3, 3, 4, 7, requires_grad=True)
        args = (ids, hidden, tape, peers)
        for normalized in (False, True):
            model = Estimator(replace(self.cfg, normalize_exchange=normalized))
            params = [tape, *model.parameters()]
            actual = model.loss(*args)
            grads = torch.autograd.grad(actual, params)
            with patch.object(Attention, "forward", reference):
                expected = model.loss(*args)
                reference_grads = torch.autograd.grad(expected, params)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(grads, reference_grads, rtol=1e-4, atol=1e-6)
            forbidden = (hidden[:, :4].cumsum(1) > 0)[:, None, :, None]
            self.assertEqual(int(grads[0].masked_select(forbidden).count_nonzero()), 0)
            self.assertGreater(int(grads[0].count_nonzero()), 0)

    @torch.no_grad()
    def check_reference(self, model):
        # Independently assemble the graph. Both exchanges must use the local
        # states even if one direction is computed earlier in Python.
        cfg = model.cfg
        hidden = probe_masks(cfg.inputs, cfg.outputs)
        self.assertEqual(len(hidden.unique(dim=0)), 27)
        ids = torch.randint(cfg.vocab, hidden.shape)
        tape = torch.randn(len(ids), cfg.depth, cfg.length, cfg.native_width)
        history = torch.randint(cfg.vocab, (len(ids), 4))
        model.law.normal_()
        pos = torch.arange(cfg.length)
        causal = pos[:, None] >= pos[None, :]
        prefix = pos < hidden.long().argmax(1, keepdim=True)
        allowed = causal & prefix[:, None, None, :]
        f = model.fwd.initial(ids, hidden) + model.law
        b = model.bwd.initial(ids, hidden)
        inputs = model.fwd.embed(history) + model.fwd.position[[0, 1, 0, 1]]
        direct = f + model.history(f, inputs)
        peer = f + model.peer(f, direct, causal)
        f = torch.cat([direct, peer, f])
        b = b.repeat(3, 1, 1)
        for depth in range(cfg.depth):
            a, z = model.fwd.blocks[depth], model.bwd.blocks[depth]
            x, y = a.local_norm(f), z.local_norm(b)
            safe = tape[:, depth].masked_fill(~prefix[..., None], 0)
            native = F.layer_norm(safe, (cfg.native_width,)).repeat(3, 1, 1)
            u = f + a.self_attn(x, x, causal)
            u = u + a.native(x, native, allowed.repeat(3, 1, 1, 1))
            v = b + z.self_attn(y, y, causal.T)
            if cfg.mirror_native:
                safe = tape[:, cfg.depth - depth - 1].masked_fill(~prefix[..., None], 0)
                reverse = F.layer_norm(safe, (cfg.native_width,)).repeat(3, 1, 1)
                visible = causal.T & prefix[:, None, None, :]
                v = v + z.native(y, reverse, visible.repeat(3, 1, 1, 1))
            else:
                self.assertIsNone(z.native)
            f = u + a.exchange(a.message_norm(u), v)
            b = v + z.exchange(z.message_norm(v), u)
            f, b = f + a.ff(f), b + z.ff(b)
        expected = model.readout(torch.cat([f, b], dim=-1))
        torch.testing.assert_close(model(ids, hidden, tape, history), expected)
        poison = tape.masked_fill(~prefix[:, None, :, None], torch.nan)
        torch.testing.assert_close(
            model(ids.masked_fill(hidden, -1), hidden, poison, history), expected
        )

    @torch.no_grad()
    def test_law_only_chain(self):
        ids = torch.randint(self.cfg.vocab, (4, self.cfg.length))
        tape = torch.randn(4, 3, 5, 7)
        factors = []
        for j in range(2, 5):
            mask = torch.ones_like(ids, dtype=torch.bool)
            mask[:, 2:j] = False
            # An arbitrary native tape must be inert when X is completely hidden.
            h = self.model(ids, mask, tape)
            torch.testing.assert_close(h, self.model(ids, mask))
            factors.append(self.model.head.logp(h[:, j], ids[:, j]))
        expected = torch.stack(factors, 1).double().cumsum(1)
        torch.testing.assert_close(self.model.log_rates(ids[:, 2:]), expected)

    def test_identical_prefixes_across_replay_lengths(self):
        tokens = torch.tensor(
            [[1, 2, 3, 4, 5], [1, 2, 3, 6, 7], [1, 2, 3, 4, 8], [1, 2, 9, 4, 5]]
        )
        offsets = torch.tensor([[0, 4], [2, 5], [5, 5], [8, 3]])
        packed = torch.randn(3, 9, 7)
        original = packed.clone()
        canonicalize_prefixes(tokens, offsets, packed)
        # Position three is shared by the first three rows. Position four is
        # shared by the first and third. Divergent prefixes keep their states.
        expected = original[:, [0, 1, 0, 3, 4, 0, 1, 7, 8]]
        self.assertTrue(torch.equal(packed, expected))


if __name__ == "__main__":
    unittest.main()
