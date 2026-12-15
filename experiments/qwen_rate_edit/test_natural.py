"""CPU checks for the curvature, constrained solve and held-out drift metric."""

import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .natural import Contexts, Fisher, response_score, solve_edit


class NaturalTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(213)

    def sample(self, *shape):
        return torch.randn(*shape, generator=self.rng)

    def test_qwen_norm_score(self):
        r = self.sample(6, 9).double().requires_grad_()
        rows = self.sample(6, 7, 9).double()
        gain = self.sample(9).double()
        eps = 0.0001
        corrected = r * torch.rsqrt(r.square().mean(-1, keepdim=True) + eps) * gain
        logits = (corrected[:, None, :] * rows).sum(-1)
        ref = torch.stack(
            [torch.autograd.grad(z.sum(), r, retain_graph=True)[0] for z in logits.T], 1
        )
        torch.testing.assert_close(response_score(r, gain, eps, rows), ref)

    def test_matrix_free_product_and_inverse(self):
        x = self.sample(12, 5)
        scores = self.sample(12, 8, 4)
        fisher = Fisher(x, scores)
        centered = scores - scores.mean(1, keepdim=True)
        dense = (centered[:, :, :, None] * x[:, None, None, :]).reshape(-1, 20)
        gram = dense.T @ dense / (12 * 7)
        rhs = F.normalize(self.sample(4, 20), dim=1)
        torch.testing.assert_close(fisher.apply(rhs), rhs @ gram)
        solved, info = fisher.inverse(rhs)
        ref = torch.linalg.solve(gram + info["ridge"] * torch.eye(20), rhs.T)
        torch.testing.assert_close(solved, ref.T, rtol=1e-4, atol=1e-5)

    def test_constraint_and_minimum_cost(self):
        # All four log rates are exactly affine in the artificial weight vector.
        g = self.sample(4, 20)
        w = self.sample(4, 5)
        f = self.sample(20, 20)
        f = f.T @ f + torch.eye(20)
        goal = torch.tensor([0.01, -0.005, 0.0, 0.0], dtype=torch.float64)
        dual = torch.linalg.solve(f, g.T).T

        def logp(states, weight):
            return ((weight - w).flatten() @ g.T).double()[None, :] - 3.0

        model = SimpleNamespace(orig=w, logp=logp)
        base = logp(None, w)[0].exp()
        state = (torch.zeros(1), torch.zeros(1), torch.ones(1, dtype=torch.float64))

        def fit(basis):
            new, rates, _ = solve_edit(model, state, base, g, basis, goal)
            torch.testing.assert_close((rates / base).log(), goal, atol=1e-5, rtol=1e-5)
            v = (new - w).flatten()
            return v @ f @ v

        self.assertLess(fit(dual), fit(g))

    def test_stable_kl_and_tv(self):
        model = SimpleNamespace(
            lm=SimpleNamespace(norm=lambda t: t), embedding=self.sample(33, 4).double()
        )
        x = self.sample(12, 5).double()
        r = self.sample(12, 4).double()
        w = self.sample(4, 5).double()
        z = w + 0.015 * self.sample(4, 5).double()
        out = Contexts.check_drift(model, (r, x), [w, z])
        p, q = [
            ((r + F.linear(x, v)) @ model.embedding.T).log_softmax(-1) for v in (w, z)
        ]
        target = torch.stack(
            [(p.exp() * (p - q)).sum(1), 0.5 * (p.exp() - q.exp()).abs().sum(1)], 1
        )
        torch.testing.assert_close(torch.from_numpy(out[:, 0]), target)
