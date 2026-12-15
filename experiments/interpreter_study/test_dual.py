import unittest

import torch
from experiments.posteriorbench_gap.model import Config, Estimator
from .dual import MultiLaw, mask_plan, full_logp, fingerprint
from .real_data import mixture, screen


class TestStreams(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1986)
        self.cfg = Config(4, 3, 529, 16, 4, width=16, depth=2, normalize_exchange=True)
        self.model = MultiLaw(self.cfg, laws=2)
        self.ids = torch.randint(529, (6, 7))
        self.history = torch.randint(529, (6, 8))
        self.law = torch.zeros(6, dtype=torch.long)
        self.mask = torch.tensor([[False, False, True, False, False, True, True]] * 6)
        self.tape = torch.randn(6, 4, 7, 16)

    def test_parent_parity(self):
        parent = Estimator(self.cfg)
        with torch.no_grad():
            self.model.offset.zero_()
        parent.load_state_dict(
            {k: v for k, v in self.model.state_dict().items() if k != "offset"}
        )
        z = parent(self.ids, self.mask, self.tape, self.history)
        w = self.model(self.ids, self.mask, self.law, self.tape, self.history)
        torch.testing.assert_close(w, z, rtol=0, atol=0)
        ref = parent.loss(self.ids, self.mask, self.tape, self.history)
        loss = self.model.loss_by_role(
            self.ids, self.mask, self.law, self.tape, self.history, self.mask, self.ids
        )
        torch.testing.assert_close(loss.mean(), ref)
        torch.testing.assert_close(
            self.model.score_factors(self.ids, self.law).cumsum(1),
            parent.log_rates(self.ids[:, 4:]),
        )
        ref.backward()
        loss.mean().backward()
        other = dict(self.model.named_parameters())
        for k, p in parent.named_parameters():
            torch.testing.assert_close(p.grad, other[k].grad, rtol=2.0e-4, atol=2.0e-6)

    def test_no_leakage(self):
        for n in [1, 3, 4]:
            ids = self.ids[:, 4 - n :]
            mask = self.mask[:, 4 - n :]
            tape = self.tape[:, :, 4 - n :]
            corrupted = tape.clone().masked_fill(
                (mask.cumsum(1) > 0)[:, None, :, None], torch.nan
            )
            changes = ids.masked_fill(mask, 511)
            ref = self.model(ids, mask, self.law, tape)
            mixed = self.model(
                changes, mask, self.law, corrupted, self.history[:, : 2 * n]
            )
            torch.testing.assert_close(mixed.chunk(3)[-1], ref)
            score = self.model.score_factors(ids, self.law)
            alt = ids.clone()
            alt[:, :n] = 12
            torch.testing.assert_close(score, self.model.score_factors(alt, self.law))
        a = fingerprint(self.ids, 4)
        b = fingerprint(self.ids.masked_fill(self.mask, 37), 4)
        torch.testing.assert_close(a[:, :, :2], b[:, :, :2])
        self.assertFalse(torch.equal(a[:, :, 2], b[:, :, 2]))

    def test_soft_target(self):
        h = torch.randn(6, 16)
        lp = full_logp(self.model.head, h)
        torch.testing.assert_close(lp.exp().sum(1), torch.ones(6))
        for v in (0, 511, 512, 528):
            torch.testing.assert_close(
                lp[:, v], self.model.head.logp(h, torch.full((6,), v))
            )
        hidden, mask, cut = mask_plan("one", 6, 4, 3, torch.Generator(), "cpu")
        y = self.ids.gather(1, cut[:, None])
        target = torch.zeros(6, 529).scatter_(1, y, 1.0)
        args = (self.ids, hidden, self.law, self.tape, self.history, mask, self.ids)
        ref = self.model.loss_by_role(*args, cut=cut)
        torch.testing.assert_close(ref, self.model.loss_by_role(*args))
        torch.testing.assert_close(
            ref, self.model.loss_by_role(*args, cut=cut, teacher=target)
        )

    def test_invariants(self):
        for mode in (
            "random",
            "mixed",
            "balanced",
            "gap",
            "scoring",
            "one",
            "inverse",
            "equal",
        ):
            mask, loss, cut = mask_plan(mode, 2048, 4, 3, torch.Generator(), "cpu")
            self.assertTrue(loss.any(1).all() and (mask | ~loss).all())
            if mode == "gap":
                self.assertTrue(((mask[:, 1:] != mask[:, :-1]).sum(1) <= 2).all())
            if mode == "random":
                self.assertTrue(torch.equal(mask.sum(1).unique(), torch.arange(1, 8)))
        rows = torch.tensor(
            [
                [7, 21826, 1636, 1],
                [21826, 1636, 1, 9],
                [2, 2, 21826, 1636],
                [2, 3, 1, 9],
            ]
        )
        kept, n = screen(rows)
        self.assertEqual(n, 3)
        torch.testing.assert_close(kept, rows[-1:])
        p = torch.tensor(
            [[[1.0e-25, 1.0e-81], [0.98, 1.0e-83], [0.98, 1.0e-83]]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(mixture(p.log()), p.mean(1).log())
        self.assertTrue(torch.isfinite(mixture(p.log() - 1000)).all())
