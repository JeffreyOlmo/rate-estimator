import unittest

import torch

from rate_estimator.model import RateEstimator, time_attention
from rate_estimator.targets import GlobalPrefixRates
from rate_estimator.train import empirical_ce


class CausalHistoryTests(unittest.TestCase):
    def test_attention_matches_reference(self):
        torch.manual_seed(111)
        module = torch.nn.MultiheadAttention(8, 2, batch_first=True)
        q, k = torch.randn(2, 5, 3, 8), torch.randn(2, 5, 6, 8)
        t = torch.arange(5)
        ref = module(
            q.flatten(1, 2),
            k.flatten(1, 2),
            k.flatten(1, 2),
            attn_mask=t.repeat_interleave(3)[:, None] < t.repeat_interleave(6),
            need_weights=False,
        )[0]
        torch.testing.assert_close(time_attention(module, q, k, 2).flatten(1, 2), ref)

    def test_peer_gradient_causality_and_depth(self):
        torch.manual_seed(111)
        model = RateEstimator(5, 7, 2, 2, 19, width=8, heads=2)
        a = torch.randn(2, 4, 5, 2, 5, requires_grad=True)
        b = torch.randn(2, 4, 5, 2, 7, requires_grad=True)
        layers = model.encode(a, b, return_layers=True)
        self.assertIsNone(torch.autograd.grad(layers[1].sum(), b, allow_unused=True)[0])
        da, db = torch.autograd.grad(layers[-1][0, 0, 2, 0], (a, b))
        for grad in (da, db):
            self.assertGreater(grad[0, 1, :2].abs().sum(), 0)
            self.assertGreater(grad[0, 1, 2].abs().sum(), 0)
            self.assertEqual(grad[0, :, 3:].abs().sum(), 0)
            self.assertEqual(grad[1].abs().sum(), 0)
        logits, _ = model(a, b)
        other = model(a[:, [1, 0, 3, 2]], b[:, [1, 0, 3, 2]])[0]
        torch.testing.assert_close(logits[:, [1, 0, 3, 2]], other)
        trimmed = model(a[:, :, :3], b[:, :, :3])[0]
        torch.testing.assert_close(logits[:, :, :3], trimmed)
        torch.testing.assert_close(
            model.law_logits(a[:, 0], b[:, 0]), model(a[:, :1], b[:, :1])[0][:, 0]
        )

    def test_global_rates_against_brute_force_including_duplicates(self):
        x = torch.tensor(
            [[0, 3, 1, 1], [0, 3, 1, 1], [0, 3, 1, 4], [0, 6, 2, 8], [0, 6, 7, 7]]
        )
        y = torch.tensor(
            [[7, 1, 2, 3], [7, 1, 2, 3], [7, 1, 2, 6], [7, 7, 4, 3], [7, 7, 1, 4]]
        )
        members = [4, 0, 1]
        row, col, mass = GlobalPrefixRates(x, y).targets(members)
        dense = torch.zeros(9, 10).index_put_((row, col), mass, accumulate=True)
        for i, index in enumerate(members):
            for j in range(1, 4):
                matching = (x[:, :j] == x[index, :j]).all(1)
                target = y[matching, j].bincount(minlength=10) / matching.sum()
                torch.testing.assert_close(dense[i * 3 + j - 1], target)

    def test_sparse_empirical_ce_matches_occurrence_average(self):
        tokens = torch.tensor([[0, 2, 1], [0, 2, 3], [0, 2, 1], [0, 4, 3]])
        winners = torch.tensor([[7, 4, 3], [7, 4, 5], [7, 4, 3], [7, 6, 5]])
        members = [1, 3]
        generator = torch.Generator().manual_seed(123)
        logits = torch.randn(1, 2, 2, 8, generator=generator, requires_grad=True)
        targets = GlobalPrefixRates(tokens, winners).targets(members)
        actual = empirical_ce(logits, targets)[0]
        logp = logits[0].log_softmax(-1)
        expected = []
        for i, window in enumerate(members):
            terms = []
            for length in (1, 2):
                matching = (tokens[:, :length] == tokens[window, :length]).all(1)
                terms.append(-logp[i, length - 1, winners[matching, length]].mean())
            expected.append(torch.stack(terms).mean())
        expected = torch.stack(expected)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), logits)[0],
            torch.autograd.grad(expected.sum(), logits)[0],
        )
