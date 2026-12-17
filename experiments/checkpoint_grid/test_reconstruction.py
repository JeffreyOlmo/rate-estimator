"""Deterministic checks for the analytic head, redaction and the rate bound."""

import unittest
import math
import torch
from torch.nn import functional as F

from .model import ReconstructedEstimator, Config
from .subject import SubjectConfig, Trajectory
from .directional import query_traces, hidden_draws
from .reconstruction import residual, SGDHead, contrast_bound, compact
from .qwen_grid import objective, objective_inputs, restore_head, Tokens, Tower
from .evaluate import evaluate


class Reconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(20)
        cls.c = SubjectConfig(vocab=11, start=2, width=8, heads=2, block=7, draws=5)
        cls.subject = Trajectory.train(cls.c, torch.randint(11, (5, 8)), 7)
        cls.model = ReconstructedEstimator(
            cls.c,
            Config(width=32, depth=2, directional=True, query_activations=True),
            cls.subject.records,
        )

    def test_all_byte_heads(self):
        head = SGDHead.from_byte_records(self.c, self.subject.records)
        for t, w in enumerate(self.model.sgd_heads):
            net = self.subject.load(t)
            torch.testing.assert_close(net.head.weight, w)
            ids = self.subject.records.text[t : t + 1, :-1]
            z = net(ids)[0]
            # Use the actual moving hidden state as a positive control.
            from .subject import trace

            state = trace(net, ids)[1][..., -self.c.width :]
            torch.testing.assert_close(
                head(state, torch.full(ids.shape, t)), z, rtol=1e-5, atol=1e-6
            )

    def test_zero_correction_and_masking(self):
        grid = self.subject.sample(5, 61, directional=True)
        paths = grid.paths.clone()
        mask = torch.ones_like(grid.spans)
        mask[:, 0, :3] = False
        mask[:, 1, :2] = False
        x = grid.inputs("cpu", self.subject, initial_only=True)
        self.assertEqual(x[-1].shape[-2], 1)

        def run(p):
            taps = query_traces(self.subject, p, mask, initial_only=True)
            return self.model(x[0], p, hidden_draws(mask), x[3], x[4], mask, taps)

        ref = run(paths)
        actual = query_traces(self.subject, paths, mask, initial_only=True)[
            :, 2, 0, -self.c.width :
        ]
        z = (self.model.sgd_heads[grid.steps] @ actual.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(
            ref[:, 2], z.log_softmax(-1) + math.log(self.c.vocab)
        )
        alt = paths.clone()
        alt[:, 3:] = (alt[:, 3:] + 1) % self.c.vocab
        torch.testing.assert_close(run(alt), ref)
        torch.testing.assert_close(compact(alt, mask)[0], compact(paths, mask)[0])
        with self.assertRaises(ValueError):
            self.model(*grid.inputs("cpu", self.subject))
        for control in (False, True):
            m, _ = evaluate(
                self.model,
                "cumulative",
                control,
                self.subject,
                paths[:2, :-1],
                5,
                918,
                "cpu",
                2,
                1e-8,
            )
            self.assertEqual(m["all"]["n"], 22)

    def test_nonzero_initial_head_and_loss(self):
        # Native autograd CE drives an evolving dense head with nonzero W_0.
        c = Tower(vocab=13, block=4, width=2, lr=0.07)
        w0 = torch.randn(13, 7)
        w = w0.clone()
        states = torch.randn(4, 4, 7)
        text = torch.randint(13, (5, 5))
        rs = []
        bank = [w.clone()]
        for h, x in zip(states, text[1:]):
            p = w.requires_grad_()
            ce = F.cross_entropy(F.linear(h, p), x[1:])
            rs.append(residual(h @ p.detach().T, x[1:]))
            w = p.detach() - c.lr * torch.autograd.grad(ce, p)[0]
            bank.append(w)
        feat = F.pad(states, (2 * (c.layers + 1) * c.width, 0, 0, 0, 1, 0))
        restored = restore_head(w0, dict(features=feat, text=text, steps=4), c)
        torch.testing.assert_close(restored, w)
        head = SGDHead(w0, states, torch.stack(rs), torch.full((4,), c.lr))
        t = torch.arange(5)
        mask = torch.ones(5, 3, dtype=torch.bool)
        pos = t[:, None].expand_as(mask)
        h = torch.randn(5, 3, 7)
        z = h @ torch.stack(bank).transpose(-2, -1)
        torch.testing.assert_close(head(h, pos), z)
        base = torch.randn_like(h)
        data = (None, None, None, base[None], base[None], h[None], None, None, head)
        prepared = objective_inputs(data, 0, (t, None, mask))
        delta = (h - base).requires_grad_()
        loss = objective(delta, head, prepared)
        self.assertLess(loss.item(), 1e-10)
        loss.backward()
        self.assertTrue(torch.isfinite(delta.grad).all())
        token = Tokens(w0, 16)
        self.assertNotIn("table", token.state_dict())
        self.assertEqual(token(torch.tensor([13])).shape, (1, 16))

    def test_radius_bound(self):
        p = torch.randn(4, 5, 7, dtype=torch.double)
        w = torch.randn(17, 7, dtype=torch.double)
        truth = p + 0.03 * torch.randn_like(p)
        tokens = torch.randint(17, (4, 11, 5))
        tokens[:, :, :4] = tokens[:, :1, :4].clone()
        logp = (p @ w.T).log_softmax(-1)
        actual = (truth @ w.T).log_softmax(-1)
        error = (actual - logp).gather(-1, tokens.transpose(1, 2)).sum(1).abs()
        bound = contrast_bound(logp, w, tokens, (p - truth).norm(dim=-1), chunk=4)
        self.assertTrue((error <= bound + 1e-11).all())
        torch.testing.assert_close(
            contrast_bound(logp, w, tokens, torch.zeros(4, 5)), torch.zeros_like(bound)
        )


class OrthogonalTest(unittest.TestCase):
    def test_frame_and_logprob_identity(self):
        from .orthogonal import centered_frame, check
        from .qwen_grid import FixedHead

        matrix = centered_frame(317, 19, 17, chunk=100)
        info = check(matrix, chunk=213)
        self.assertLess(info["gram_frobenius"], 1e-6)
        matrix = matrix.double()
        w = FixedHead(matrix)
        h = torch.randn(23, 19, dtype=torch.double, requires_grad=True)
        t = torch.arange(23)
        z = w(h, t)
        a = z.log_softmax(-1)
        centered = a - a.mean(-1, keepdim=True)
        torch.testing.assert_close(centered @ matrix, h, atol=2e-7, rtol=2e-7)
        err = a - a.roll(1, 0)
        diff = h - h.roll(1, 0)
        torch.testing.assert_close(
            err.square().mean(-1),
            diff.square().sum(-1) / len(matrix) + err.mean(-1).square(),
            atol=1e-7,
            rtol=1e-7,
        )
        a.sum().backward()
        self.assertIsNone(matrix.grad)
        self.assertTrue(torch.isfinite(h.grad).all())
        with self.assertRaises(ValueError):
            centered_frame(10, 10, 1)

    def test_body_changes_but_frame_is_immutable(self):
        from .orthogonal import centered_frame
        from .qwen_grid import update
        from types import SimpleNamespace

        class Mini(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = torch.nn.Embedding(47, 8)
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Identity() for _ in range(24)]
                )

            def forward(self, input_ids, use_cache):
                a = self.embed_tokens(input_ids)
                for layer in self.layers:
                    a = layer(a)
                return SimpleNamespace(last_hidden_state=a)

        c = Tower(vocab=47, block=4, width=3, random_init=True, frozen_head=True)
        net = Mini()
        m0 = net.embed_tokens.weight.detach().clone()
        head = centered_frame(c.vocab, 8, 15)
        expected = head.clone()
        with torch.no_grad():
            *_, r, _ = update(
                net, torch.tensor([[0, 1, 2, 3, 4]]), torch.randn(8, 3), c, head
            )
        self.assertIsNone(r)
        self.assertTrue(torch.equal(head, expected))
        self.assertFalse(torch.equal(net.embed_tokens.weight, m0))


if __name__ == "__main__":
    unittest.main()
