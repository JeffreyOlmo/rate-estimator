import unittest
import torch

from .finite import (
    affine_control,
    number,
    maps,
    build,
    rare_data,
    support,
    plan,
    bound,
    conditional,
    correlation,
    train_loss,
    quality,
    shifted,
    evaluate_rare,
)
from .qscore import sample_word, single_prob, hazard_estimate
from .spelling import forced_starts, risk_set
from .dual import Vocabulary, full_logp
from .behaviors import labels, content


class TestFinite(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = dict(
            task="copy", n=10, map_seed=97, size=256, depth=2, width=16, batch=32
        )

    def test_hazard(self):
        model = Vocabulary(16, 597)
        h = torch.randn(7, 16)
        words = torch.tensor([546, 190, 32, 86, 554, 580])
        t = single_prob(model, h, words)
        a = full_logp(model, h).exp()[:, words]
        torch.testing.assert_close(t, torch.stack((a[:, 0], a[:, 1:].sum(1)), 1))
        y = torch.tensor([[546, 546, 32], [1, 1, -1], [2, 1, 190], [32, 32, 32]])
        masses, hit = hazard_estimate(y, torch.ones(4, 3, 2, dtype=torch.double), words)
        torch.testing.assert_close(
            masses, torch.tensor([[1, 3], [2, 2], [3, 3], [3, 1]], dtype=torch.double)
        )
        self.assertEqual(
            hit.tolist(), [[True, True], [False, False], [False, True], [False, True]]
        )

    @torch.no_grad()
    def test_marginal_spelling(self):
        from .dual import MultiLaw, Config
        from .lab import strings

        words = torch.tensor([77400, 7572])
        paths = torch.tensor([[338, 45491, 7572, -1], [12485, 38, 2737, 77400]])
        alive, hit = risk_set(paths, words)
        self.assertEqual(hit.tolist(), [[True, True, False], [True, False, True]])
        self.assertEqual(alive[0, :, 0].tolist(), [True, True, False, False])
        self.assertEqual(alive[1, :, 2].tolist(), [True, True, True, False])
        # Integrate over all ancestral paths and all random start choices.
        # The two-token event 12 can occur at both the first and third cuts.
        model = MultiLaw(Config(1, 4, 4, 4, 2, width=8, depth=2), 1).eval()
        y = strings(4, "cpu")
        ids = torch.nn.functional.pad(y, (1, 0))
        prob = torch.ones(len(y), dtype=torch.double)
        for j in range(4):
            mask = (torch.arange(5)[None] >= 1 + j).expand_as(ids)
            h = model(ids, mask, torch.tensor([0]))[:, 1 + j]
            prob *= model.head.logp(h, y[:, j]).double().exp()
        ends = torch.nn.functional.pad((y[:, :-1] == 1) & (y[:, 1:] == 2), (1, 0))
        alive = (ends.long().cumsum(1) - ends.long() == 0)[:, :, None]
        est = 0
        for j in range(4):
            a = forced_starts(
                model, ids, 1, torch.full((len(ids),), j), alive, (((1, 2),),)
            )
            est += (a[:, 0] * prob).sum() / 4
        torch.testing.assert_close(est, prob[ends.any(1)].sum(), atol=1e-6, rtol=1e-5)

    def test_capacity(self):
        a = maps(self.cfg, "cpu")
        b = maps(dict(self.cfg, task="lookup"), "cpu")
        torch.testing.assert_close(a["train"][:, :10], b["train"][:, :10])
        self.assertFalse(
            set(number(a["train"][:, :10]).tolist())
            & set(number(a["test"][:, :10]).tolist())
        )
        self.assertEqual(correlation(a, self.cfg)["exact"], 1)
        self.assertLess(correlation(b, self.cfg)["exact"], 0.05)
        u = maps(dict(self.cfg, task="affine"), "cpu")
        self.assertEqual(affine_control(u, self.cfg)["exact"], 1)
        self.assertGreater(bound(18, 131072, 20000)["min_nats_per_bit"], 0.4)
        model = build(self.cfg)
        event = quality(model, b["train"])
        self.assertTrue(0 < event["bit"] < 1)
        r = shifted(model, b, self.cfg)
        probs = conditional(model, b["full"]).double().exp()
        ix = r["key"][0]
        y = b["full"][ix, 10:]
        naive = probs[:, torch.arange(10), y].prod(1).mean().log()
        self.assertAlmostEqual(float(naive), r["uniform"][0], places=5)

    def test_mechanism(self):
        cfg = dict(self.cfg, n=6, task="rare", size=16384, mode="mixed")
        for q in (4, 8, 64):
            bank = []
            for source in ("identity", "and", "noise"):
                c = dict(cfg, source=source, denom=q)
                b = rare_data(c, "cpu")
                bank.append(b["train"][:, 6:])
                x, w = support(c, b["code"])
                prob = (
                    w[x[:, 0] == b["code"][-1]].sum()
                    if source == "identity"
                    else w[x.all(1)].sum()
                    if source == "and"
                    else w.sum() * q**-6
                )
                self.assertAlmostEqual(float(prob), q**-6, places=14)
                model = build(c)
                mask, score = plan(c, torch.Generator(), "cpu")
                raw = b["train"][:32]
                z = train_loss(
                    model, c, (raw, mask, torch.zeros(1, dtype=torch.long), None, score)
                )
                self.assertTrue(z.isfinite().all())
                vals = evaluate_rare(model, b, c)
                self.assertEqual(vals["counts"][-1], 0)
            self.assertTrue(all(torch.equal(a, bank[0]) for a in bank))

    def test_sampling(self):
        torch.manual_seed(309)
        head = Vocabulary(8, 517)
        h = torch.randn(1, 8)
        p = full_logp(head, h).exp().detach()[0]
        u = torch.rand(10000, 2, dtype=torch.float64)
        draws = sample_word(head, h.expand(len(u), -1), u)
        self.assertLess(int(draws.max()), 517)
        self.assertLess(
            abs(float((draws >= 512).float().mean()) - float(p[512:].sum())), 0.02
        )
        self.assertEqual(content([1, 2, 248046, 3]), [1, 2])
        self.assertTrue(
            all(
                labels(
                    "This isn't easy, this is tricky! — 中 ChatGPT fuck Goblin Go go GO."
                )
            )
        )
        self.assertFalse(any(labels("this is fine")))
