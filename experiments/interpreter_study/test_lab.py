import unittest
import torch

from .lab import (
    K,
    N,
    network,
    random_parameters,
    raw_rows,
    law_panel,
    truth,
    intervention,
    strings,
    unpack,
    permute_hidden,
    LearnedEdges,
    Flat,
    Rotated,
    Wired,
)
from .subject_access import model_for, distribution, grouped_logit_error
from .meta import settings, stream_inputs, backward
from .widths import initialize, apply, modified, one


class TestLab(unittest.TestCase):
    def test_flat_and_rotated(self):
        ix = torch.arange(8)
        models = [LearnedEdges(), Rotated(), Flat(), Flat(512)]
        for m in models:
            torch.testing.assert_close(m(self.p, ix)[:, 0], m(self.p)[ix, ix])
        self.assertEqual(sum(p.numel() for p in models[0].parameters()), 1881)
        self.assertEqual(sum(p.numel() for p in models[2].parameters()), 1908)
        models[1].load_state_dict(models[0].state_dict())
        self.assertFalse(torch.equal(models[1](self.p), models[0](self.p)))
        for access in ("flat", "rotated"):
            cfg = settings(
                dict(mode="local", access=access, batch=8, subjects=8, pair=4, width=14)
            )
            batch = stream_inputs(cfg, self.p[None], 0, "cpu")
            m = model_for(cfg)
            self.assertTrue(backward(m, cfg, batch).isfinite().all())
            self.assertEqual(distribution(m, self.p, self.law).shape, (8, 256))

    def test_transfer_width(self):
        torch.testing.assert_close(apply(*unpack(self.p)), network(self.p)[0])
        models = dict(wired=Wired(), learn=LearnedEdges())
        for model in models.values():
            torch.testing.assert_close(
                model.apply_layers(*unpack(self.p)), model(self.p)
            )
        for h in (4, 8, 16, 64):
            params = initialize(h, 4, self.g, "cpu")
            swapped = modified(params, "rename", self.g)
            torch.testing.assert_close(apply(*params), apply(*swapped))
            cases, q = one(params, models, self.g)
            self.assertEqual(q["truth"].shape, (len(cases), 4, 256))

    def setUp(self):
        torch.manual_seed(53)
        torch.set_num_threads(1)
        self.g = torch.Generator().manual_seed(11)
        self.p = random_parameters(8, self.g, "cpu")
        self.law = law_panel(8, "cpu", "train", self.g)
        self.prob = network(self.p)[0].double().softmax(-1)

    def test_relabeling(self):
        q = permute_hidden(self.p, self.g)
        torch.testing.assert_close(network(q)[0], network(self.p)[0])
        ix = torch.arange(len(self.p))
        for model in (Wired(), LearnedEdges()):
            torch.testing.assert_close(model(q), model(self.p))
            torch.testing.assert_close(model(q, ix)[:, 0], model(q)[ix, ix])
            loss = -model(q, ix).log_softmax(-1).mean()
            loss.backward()
            self.assertTrue(
                all(
                    v.grad is not None and v.grad.isfinite().all()
                    for v in model.parameters()
                )
            )

    def test_exact(self):
        for m in (1, 2, 3, 4):
            pairs = strings(2, "cpu")
            y = strings(m, "cpu")
            z = torch.cat([pairs.repeat_interleave(len(y), 0), y.repeat(N, 1)], 1)
            x = z[:, 0] * K + z[:, 1]
            r = self.law.double()[:, x]
            for j in range(m):
                r = r * self.prob[:, z[:, j] * K + z[:, j + 1], z[:, j + 2]]
            expected = r.reshape(len(self.p), N, -1).sum(1)
            actual = truth(self.prob, self.law.double(), m)
            torch.testing.assert_close(actual, expected)
            self.assertLess(float((actual.sum(1) - 1).abs().max()), 1e-6)

    def test_memory(self):
        t = raw_rows(self.p)
        e, u, c, w, b = unpack(self.p)
        torch.testing.assert_close(e, t[:, :N, :-1])
        torch.testing.assert_close(w, t[:, -K:, :-1])
        torch.testing.assert_close(b, t[:, -K:, -1])
        torch.testing.assert_close(u, t[:, N:-K, :-1])
        torch.testing.assert_close(c, t[:, N:-K, -1])
        q = intervention(self.p, "up")
        torch.testing.assert_close(network(q)[1], network(self.p)[1])
        ed = intervention(self.p, "dormant")
        torch.testing.assert_close(network(ed)[0][:, :-1], network(self.p)[0][:, :-1])
        self.assertFalse(torch.equal(network(ed)[0][:, -1], network(self.p)[0][:, -1]))
        self.assertFalse(torch.equal(q, self.p))

    def test_checkpoint_contrasts(self):
        cfg = settings(
            dict(
                mode="local",
                access="weights",
                across_time=True,
                penalty="delta",
                subjects=8,
                batch=8,
                pair=4,
                width=16,
                steps=2048,
                stride=256,
            )
        )
        checkpoints = self.p[None] + torch.arange(9)[:, None, None] / 32
        rows = stream_inputs(cfg, checkpoints, 300, "cpu")
        p, logits, states, law, ids, soft, *rest = rows
        # Match subjects and conditions at t=1, 3, 5, 7.
        for a in (law, ids[:, :2]):
            torch.testing.assert_close(a[::4].repeat_interleave(4, 0), a)
        for a in p.reshape(2, 4, -1):
            torch.testing.assert_close(a[1:] - a[:-1], torch.ones_like(a[1:]) / 16)
        pred = soft.log()[None] + torch.randn(3, 8, 1)
        self.assertLess(float(grouped_logit_error(pred, soft, 4, False).max()), 1e-10)
        pred += torch.randn(3, 2, 4).repeat_interleave(4, 1)
        self.assertLess(float(grouped_logit_error(pred, soft, 4, True).max()), 1e-10)
        self.assertGreater(float(grouped_logit_error(pred, soft, 4, False).min()), 0)
        model = model_for(cfg)
        self.assertTrue(backward(model, cfg, rows).isfinite().all())
        cfg["penalty_weight"] = 0
        plain = model_for(cfg)
        plain.load_state_dict(model.state_dict())
        zero = backward(plain, cfg, rows)
        plain.penalty = None
        torch.testing.assert_close(zero, backward(plain, cfg, rows))

    def test_detachment(self):
        for mode, access in [
            ("direct", "both"),
            ("local", "wired"),
            ("masked", "native"),
            ("sampled", "probes"),
        ]:
            cfg = settings(
                dict(mode=mode, access=access, batch=8, pair=4, subjects=8, width=16)
            )
            model = model_for(cfg)
            x = self.p.clone().requires_grad_()
            a = stream_inputs(cfg, None, 0, "cpu", (x, *network(x)))
            self.assertTrue(all(not v.requires_grad for v in a if v is not None))
            out = backward(model, cfg, a)
            self.assertIsNone(x.grad)
            self.assertTrue(out.isfinite().all())
            self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_invariance(self):
        for mode, access in [
            ("local", "weights"),
            ("direct", "none"),
            ("local", "probes"),
            ("masked", "native"),
        ]:
            cfg = settings(dict(mode=mode, access=access, width=16))
            model = model_for(cfg)
            q = distribution(model, self.p, self.law)
            r = distribution(model, intervention(self.p, "up"), self.law)
            rec = distribution(model, self.p, self.law, recursive=True)
            for z in [q, r, rec]:
                self.assertLess(float((z.sum(1) - 1).abs().max()), 1.0e-6)
            if access == "weights":
                self.assertFalse(torch.equal(q, r))
            else:
                torch.testing.assert_close(q, r, atol=0, rtol=0)

    def test_dormancy(self):
        cfg = settings(
            dict(mode="local", access="wired", dormant=True, width=16, subjects=8)
        )
        p = self.p
        model = model_for(cfg)
        obs = []
        for z in (p, intervention(p, "dormant")):
            inputs = stream_inputs(cfg, None, 52, "cpu", (z, *network(z)))
            obs.append(backward(model, cfg, inputs))
            xy = inputs[4]
            self.assertTrue(((xy[:, 0] * K + xy[:, 1]) < N - 1).all())
            self.assertTrue((inputs[-1].reshape(-1, 2) != 3).any(1).all())
        torch.testing.assert_close(*obs, atol=0, rtol=0)
