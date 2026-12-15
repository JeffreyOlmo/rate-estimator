"""Verify compressed and expanded derivatives against dense float64 softmax."""

import unittest
from types import SimpleNamespace
import torch
from .exact import Geometry, head_fisher, grouped_delta, rate_jac, RIDGE


class Norm:
    def __init__(self):
        self.weight = torch.randn(7) * 0.1
        self.eps = 1e-5

    def __call__(self, z):
        return (
            z
            * (z.square().mean(-1, keepdim=True) + self.eps).rsqrt()
            * (1 + self.weight)
        )


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(96)
        self.r = torch.randn(14, 7)
        self.x = torch.randn(14, 11)
        self.model = SimpleNamespace(
            lm=SimpleNamespace(norm=Norm()),
            orig=torch.randn(7, 11) * 0.2,
            embedding=torch.randn(299, 7) * 0.4,
        )
        self.paths = torch.arange(14).view(7, 2)
        self.weights = torch.arange(1, 8).double() / 28
        self.geo = Geometry(
            self.model, self.r, self.x, {"x": self.paths}, {"x": self.weights}, []
        )
        self.geo.select(None, [264], [54, 99, 242])

    def test_grouped(self):
        h = self.geo.h0.double()
        p = (h @ self.model.embedding.double().T).softmax(1)
        tokens = self.geo.ids
        u = torch.randn(4, 7, dtype=torch.float64) * 0.1
        _, q, kl = grouped_delta(p[:, tokens], h @ u.T)
        e = self.model.embedding.double()
        e[tokens] += u
        ref = (h @ e.T).log_softmax(1)
        torch.testing.assert_close(q, ref.exp()[:, tokens])
        torch.testing.assert_close(kl, (p * (p.log() - ref)).sum(1))

        def obj(u):
            return self.geo.mass @ grouped_delta(p[:, tokens], h @ u.T)[2]

        mat = torch.autograd.functional.hessian(obj, u).reshape(28, 28)
        torch.testing.assert_close(head_fisher(h, q, self.geo.mass), mat)

    def test_joint(self):
        a = self.geo
        w = a.w + torch.randn_like(a.w) * 0.02
        u = torch.randn_like(a.u0).double() * 0.01
        rates, loss, obj, H, g, J, data = a.terms(w, u, True)
        dirs, c, b, gv, jv = a.expand(w, u, data, torch.arange(4).double(), None)
        direction = torch.randn_like(u) * 0.1
        t = torch.zeros(2, dtype=torch.float64, requires_grad=True)

        def calc(t):
            dw = w.double() + dirs[0].double() * t[1]
            du = u + direction * t[0]
            h = a.norm(a.r.double() + a.x.double() @ dw.T)
            e = a.e.double()
            e[a.ids] += du
            logp = (h @ e.T).log_softmax(1)
            val = (
                a.mass @ (a.p.double() * (a.p.double().log() - logp)).sum(1)
                + 0.5 * (a.penalty * du.square()).sum()
                + 0.5 * RIDGE * (dw - a.w).square().sum()
            )
            return (
                val,
                rate_jac(logp[:, a.ids], self.paths, self.weights)[0].log(),
                logp,
            )

        val, lprog, logits = calc(t)
        grad = torch.autograd.functional.jacobian(lambda t: calc(t)[0], t)
        jac = torch.autograd.functional.jacobian(lambda t: calc(t)[1], t)
        d = torch.autograd.functional.jacobian(
            lambda t: calc(t)[2], t, vectorize=True, strategy="forward-mode"
        )
        fisher = torch.einsum("n,nv,nvi,nvj->ij", a.mass, logits.exp(), d, d)
        torch.testing.assert_close(val, obj, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(lprog, rates.log(), atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(
            grad, torch.stack([g @ direction.flatten(), gv[0]]), atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            jac,
            torch.cat([(J @ direction.flatten())[:, None], jv], 1),
            atol=2e-6,
            rtol=1e-5,
        )
        torch.testing.assert_close(fisher[1, 1], b[0, 0] - RIDGE, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            fisher[1, 0], c[0] @ direction.flatten(), atol=1e-6, rtol=1e-5
        )

    def test_finite(self):
        a = self.geo
        target = a.base * torch.tensor([1.5, 0.6, 1.0, 1.0])
        patches, history = a.fit(target, 5)
        self.assertLess(history[-1]["max_log_error"], 1e-5)
        self.assertLess(
            history[-1]["objective"],
            next(t["objective"] for t in history if t["stage"] == "joint"),
        )
        self.assertGreater(float((patches[-1][0] - a.w).norm()), 0.0)

    def test_conservative_steps_restore_rates(self):
        a = self.geo
        target = a.base * torch.tensor([1.5, 0.45, 1.0, 1.0])
        _, history = a.fit(target, joint_steps=3, conservative=True)
        self.assertLess(max(row["max_log_error"] for row in history[1:]), 1e-5)
        objectives = [
            row["objective"] for row in history[1:] if row["stage"] == "output"
        ]
        self.assertGreater(len(objectives), 1)
        self.assertTrue(all(b <= a for a, b in zip(objectives, objectives[1:])))
