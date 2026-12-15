"""Small exact checks for the whole-tower classifier rate edit."""

import unittest
import torch
from .wide import parallel_delta, pack, unpack, basis, projected_fisher, rate_info


class WideTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(133)
        torch.set_num_threads(1)

    def test_parallel_gradient_and_cache(self):
        for n in [1, 17, 75]:
            q, k, v = [
                torch.randn(2, n, 2, 4, dtype=torch.double, requires_grad=True)
                for i in range(3)
            ]
            g, beta = [
                torch.rand(2, n, 2, dtype=torch.double, requires_grad=True)
                for i in range(2)
            ]
            args = (q, k, v, g, beta)
            fast, state = parallel_delta(
                q, k, v, -g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True
            )
            z = torch.zeros_like(state)
            out = []

            def normalize(x):
                return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()

            for t in range(n):
                col = normalize(k[:, t]).unsqueeze(-1)
                z = z * torch.exp(-g[:, t, :, None, None])
                value = beta[:, t, :, None] * (v[:, t] - (z * col).sum(-2))
                z = z + col * value.unsqueeze(-2)
                out.append(0.5 * (normalize(q[:, t]).unsqueeze(-1) * z).sum(-2))
            slow = torch.stack(out, 1)
            torch.testing.assert_close(slow, fast)
            torch.testing.assert_close(z, state)
            a = torch.autograd.grad(fast.square().sum() + state.square().sum(), args)
            b = torch.autograd.grad(slow.square().sum() + z.square().sum(), args)
            for x, y in zip(a, b):
                torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-9)

    def test_correlated_keys(self):
        # Near-identical keys make an explicit series of matrix powers unstable.
        q = torch.ones(1, 75, 1, 4)
        v = torch.randn_like(q)
        g = torch.zeros(q.shape[:-1])
        out, state = parallel_delta(
            q,
            q,
            v,
            g,
            torch.ones_like(g),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(out, 0.5 * v, atol=5e-6, rtol=1e-5)

    def test_kl(self):
        A = torch.randn(5, 3, 11, dtype=torch.double)
        base = torch.randn(3, 11, dtype=torch.double)
        p = base.softmax(1)

        def kl(x):
            logits = base + torch.einsum("j,jkh->kh", x, A)
            return (p * (base.log_softmax(1) - logits.log_softmax(1))).sum(1).mean()

        H = torch.autograd.functional.hessian(kl, torch.zeros(5, dtype=torch.double))
        torch.testing.assert_close(projected_fisher(p, A), H)
        j = torch.randn(3, 5, dtype=torch.double)
        a = basis(H, j, [1, 2, 3, 4])
        torch.testing.assert_close(j @ a, torch.eye(3, dtype=torch.double))
        self.assertEqual(float(a[0].norm()), 0.0)

    def test_transport(self):
        r = torch.rand(3, 4, dtype=torch.double) * 0.01
        x = torch.randn(3, 4, 7, dtype=torch.double)
        t = torch.tensor([10.0, 1.0, 1.0], dtype=torch.double).log()
        val, info = rate_info(x, x + t[:, None, None], r)
        torch.testing.assert_close(val, t)
        torch.testing.assert_close(
            torch.tensor(info["mean"], dtype=r.dtype), r.mean(1) * t.exp()
        )

    def test_delta(self):
        x = torch.randn(1024, 10).bfloat16().float()
        y = x + 0.0001 * torch.randn_like(x)
        y[0] = 0
        self.assertTrue(torch.equal(unpack(x, pack(x, y)), y))
