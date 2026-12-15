import unittest
import torch
from .edits import changes, verify_edit, probes, marginal, student_logs, first_logs
from .dual import MultiLaw, Config, DenseHead
from .real_data import mixture


class TestEdits(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(204)
        self.x = torch.randint(8, (13, 4))
        self.q = torch.randint(8, (6, 3))
        self.bank = dict(train=torch.randint(8, (100, 7)), support=self.x, n=4, id=0)
        self.refs = dict(q=self.q, kind=torch.zeros(6, dtype=torch.long))
        self.idx = probes([self.bank], [self.refs], 30)[0][0]

    def test_column(self):
        h = torch.randn(3, 8)
        w = torch.randn(8, 30)
        bias = torch.randn(30)
        idx = self.idx[0]
        log = (h @ w + bias).log_softmax(-1).gather(1, idx)
        self.assertLess(verify_edit(h, w, bias, idx, log), 1.0e-4)
        one = idx[:1, [0, 0, 2, 3]]
        self.assertLess(verify_edit(h[:1], w, bias, one, first_logs(log)), 1e-4)
        self.assertGreater(
            (changes(log) - changes(log, bias[idx[0, 1:]][None])).abs().max().item(),
            0.001,
        )

    def test_mixture(self):
        z = torch.randn(6, 13, 3, 30).log_softmax(-1).double()
        raw = z.gather(-1, self.idx[:, None].expand(-1, 13, -1, -1))
        result = mixture(changes(raw))
        agg = changes(marginal(raw))
        torch.testing.assert_close(result[:, 0], agg[:, 0])
        self.assertGreater((result[:, 1:] - agg[:, 1:]).abs().max().item(), 0.001)
        for i, query in enumerate(self.idx):
            _, u, v, w = query[0].tolist()
            target = query[:, 0].clone()
            target[-1] = v
            for j in range(4):
                new = z[i].clone()
                old = new[:, :, v].clone()
                if j == 1:
                    new[:, :, v] = (old + new[:, :, u]) / 2
                if j == 2:
                    new[:, :, v] = new[:, :, u]
                if j == 3:
                    new[:, :, v] = old + (new[:, :, u] - new[:, :, w]) / 2
                post = new.softmax(-1)[:, torch.arange(3), target].prod(1).mean()
                self.assertAlmostEqual(float(post.log()), float(result[i, j]), places=5)

    def test_prediction(self):
        for head in ["default", "basis"]:
            model = MultiLaw(Config(4, 3, 30, 8, 2, width=8, depth=2), 1).eval()
            if head == "basis":
                model.head = DenseHead(8, 30, torch.randn(8, 30))
            entry, e = student_logs(model, self.bank, self.idx)
            known, _ = student_logs(model, self.bank, self.idx, True)
            if head == "basis":
                self.assertLess(e, 1.0e-4)
            xy = torch.cat((self.x[:6], self.q), 1)
            xy[:, -1] = self.idx[:, 0, 2]
            pred = model.score_factors(xy, torch.tensor([0])).sum(1)
            torch.testing.assert_close(
                entry["formula"][:, 0], pred, atol=1.0e-5, rtol=1.0e-5
            )
            self.assertEqual(known["formula"].shape, (6, 4))
            xy[:, 4] = self.idx[:, 0, 2]
            direct = model.score_factors(xy, torch.tensor([0]))[:, 0]
            torch.testing.assert_close(
                direct, entry["first_formula"][:, 0], atol=1e-5, rtol=1e-5
            )
            if head == "basis":
                torch.testing.assert_close(
                    direct, entry["first_basis"][:, 0], atol=1e-5, rtol=1e-5
                )
