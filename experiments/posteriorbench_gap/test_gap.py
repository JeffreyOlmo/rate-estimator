"""Local unit and end-to-end checks. No Qwen weights or network required."""

from pathlib import Path
import tempfile
import unittest

import torch

from .evaluate import evaluate, inverse, proposal_stats
from .model import Config, Estimator, masks, Vocabulary
from .prepare import native_rows, vocab_argmax
from .score import score
from .train import fit, load_bank


def small():
    cfg = Config(2, 2, 13, 7, 2, width=8, heads=2, depth=2)
    model = Estimator(cfg)
    x = torch.tensor([[1, 2, 5, 6], [1, 3, 5, 7], [2, 2, 6, 5], [2, 3, 7, 6]])
    h = torch.randn(4, 2, 4, 7)
    h[1, :, 0] = h[0, :, 0]
    h[3, :, 0] = h[2, :, 0]
    return model, x, h


class GapTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(211)
        torch.set_num_threads(1)

    def test_sampling(self):
        cfg = small()[0].cfg
        g = torch.Generator().manual_seed(77)
        patterns = masks(cfg, 4096, g, mode="mixed")
        self.assertEqual(len(patterns.unique(dim=0)), 15)
        self.assertTrue(patterns.any(1).all())
        cfg = Config(4, 4, 16, 8, 2, depth=2)
        sampled = masks(cfg, 20000, g, mode="mixed")
        self.assertEqual(len(sampled.unique(dim=0)), 120)
        for side in sampled.split(4, 1):
            self.assertTrue(
                (
                    (side[:, 1:] != side[:, :-1]).sum(1) + side[:, 0] + side[:, -1] <= 2
                ).all()
            )
        rate = masks(cfg, 100, g, mode="scoring")
        self.assertTrue(rate[:, :4].all() and rate[:, -1].all())

    def test_filter_precedes_truncation_and_keeps_draws(self):
        bank = dict(
            prompt=[21, 21826],
            row_ids=[3, 1, 2, 4],
            responses=[[1, 7, 21826, 1636], [1636, 8], [7, 8, 2], [7, 8, 9]],
        )
        result = list(native_rows(bank, 2, 112))
        self.assertEqual(sorted(rid for rid, _, _ in result), [2, 4])
        self.assertEqual([x for _, _, x in result], [(7, 8)] * 2)
        self.assertEqual(result, list(native_rows(bank, 2, 112)))

    def test_exact_normalization(self):
        vocab = Vocabulary(8, 1033)
        states = torch.randn(2, 8)
        p = vocab.logp(
            states[:, None].expand(2, 1033, 8), torch.arange(1033).expand(2, -1)
        )
        torch.testing.assert_close(p.exp().sum(-1), torch.ones(2))
        weight = torch.randn(71, 8)
        torch.testing.assert_close(
            vocab_argmax(states, weight, 9), (states @ weight.T).argmax(-1)
        )

    def test_no_token_or_tape_leakage(self):
        model, x, tape = small()
        model.eval()
        hidden = torch.tensor(
            [[0, 1, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.bool
        )
        changed = x.clone()
        changed[hidden] = 12
        contaminated = tape.masked_fill(
            (hidden.cumsum(1) > 0)[:, None, :, None], torch.nan
        )
        hist = torch.randint(13, (4, 4))
        clean = model(x, hidden, tape, hist)
        torch.testing.assert_close(clean, model(changed, hidden, contaminated, hist))
        torch.testing.assert_close(clean[-4:], model(x, hidden, tape))
        torch.testing.assert_close(
            clean[-4:], model(x, hidden, tape, hist.flip(0))[-4:]
        )
        # Visible activations have an actual effect.
        self.assertFalse(
            torch.allclose(clean, model(x, hidden, torch.zeros_like(tape), hist))
        )
        all_hidden = torch.ones_like(hidden)
        torch.testing.assert_close(model(x, all_hidden, tape), model(x, all_hidden))

    def test_loss_and_stacks(self):
        model, x, tape = small()
        mask = torch.tensor(
            [[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 1, 1]], dtype=torch.bool
        )
        state = model(x, mask, tape)
        per_token = -model.head.logp(state, x)
        reference = ((per_token * mask).sum(1) / mask.sum(1)).mean()
        loss = model.loss(x, mask, tape, None)
        torch.testing.assert_close(loss, reference)
        model.loss(x, mask, tape, x).backward()
        for stack in [model.fwd, model.bwd]:
            for block in stack.blocks:
                self.assertGreater(float(block.exchange.q.weight.grad.abs().sum()), 0)
        self.assertTrue(set(model.fwd.parameters()).isdisjoint(model.bwd.parameters()))
        self.assertGreater(
            float(model.fwd.blocks[0].native.kv.weight.grad.abs().sum()), 0
        )

    def test_rate_and_posterior_masks(self):
        model, s, tape = small()
        x, y = s.split(2, dim=1)
        logp = model.log_rates(y)
        torch.testing.assert_close(logp[:, 0], model.log_rates(y[:, :1])[:, 0])
        r = inverse(model, x, tape, y)
        terms = []
        for i in range(2):
            mask = torch.ones_like(s, dtype=torch.bool)
            mask[:, :i] = False
            mask[:, 2:] = False
            terms.append(model.head.logp(model(s, mask, tape)[:, i], s[:, i]))
        torch.testing.assert_close(r.diag(), sum(terms).double())
        torch.testing.assert_close(
            logp, Estimator.restore(model.snapshot()).log_rates(y)
        )

    def test_importance(self):
        prior = torch.tensor([0.2, 0.3, 0.5], dtype=torch.double)
        hit = torch.tensor([[1, 1, 0], [0, 0, 1]], dtype=torch.bool)
        logq = torch.tensor(
            [[0.4, 0.4, 0.2], [0.25, 0.25, 0.5]], dtype=torch.double
        ).log()
        res = proposal_stats(
            prior, hit, logq, 0.1, 100000, torch.Generator().manual_seed(23)
        )
        torch.testing.assert_close(
            res["hit_probability"], prior.new_tensor([0.77, 0.5])
        )
        torch.testing.assert_close(
            res["is_estimate"], prior.new_tensor([0.5, 0.5]), atol=0.01, rtol=0
        )
        self.assertTrue(
            (res["hit_probability"] + 1e-12 >= torch.exp(-res["proposal_kl"])).all()
        )
        self.assertTrue(
            (
                res["raw_hit_probability"] + 1e-12 >= torch.exp(-res["posterior_kl"])
            ).all()
        )
        ref = proposal_stats(prior, hit, logq, 1, 8, torch.Generator())
        torch.testing.assert_close(
            ref["relative_variance"], ref["iid_relative_variance"]
        )

    def test_legacy_resume_keeps_forward_only_layout(self):
        _, x, tape = small()
        parts = {
            name: torch.tensor([[4 * i + j, j] for j in range(4)])
            for i, name in enumerate(("discovery", "train", "dev", "test"))
        }
        bank = dict(tokens=x, tape=tape, splits=parts, meta=dict(n=2, m=2, vocab=13))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args = (3, 0.001, 2, 17, "mixed", False, "cpu", 1)
            fit(bank, root / "first", 1, *args, mirror_native=False)
            saved = torch.load(root / "first/last.pt", weights_only=True)
            for section in ("config", "settings"):
                self.assertFalse(saved[section].pop("mirror_native"))
            path = root / "legacy.pt"
            torch.save(saved, path)
            fit(bank, root / "resume", 2, *args, resume_from=path)
            resumed = torch.load(root / "resume/last.pt", weights_only=True)
            self.assertFalse(resumed["settings"]["mirror_native"])
            fit(bank, root / "full", 2, *args, mirror_native=False)
            full = torch.load(root / "full/last.pt", weights_only=True)
            torch.testing.assert_close(resumed["weights"], full["weights"], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "mirrored native"):
                fit(bank, root / "bad", 2, *args, resume_from=path, mirror_native=True)

    def test_fit_and_audit(self):
        _, x, tape = small()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            parts = {
                k: torch.tensor([[i * 4 + j, j] for j in range(4)])
                for i, k in enumerate(["train", "discovery", "dev", "test"])
            }
            data = dict(
                tokens=x,
                tape=tape,
                splits=parts,
                meta=dict(n=2, m=2, vocab=13, prompt=(1,), prompt_id="toy"),
            )
            torch.save(data, p / "bank.pt")
            bank = load_bank(p / "bank.pt")
            fit(bank, p / "pilot", 2, 3, 0.001, 2, 17, "mixed", False, "cpu", 1)
            model = Estimator.restore(
                torch.load(p / "pilot/best.pt", weights_only=True)
            )
            self.assertTrue(model.cfg.mirror_native)
            summary, rows = evaluate(model, bank, 16, 0.1, 14)
            self.assertEqual(len(rows), 7)
            for k in (1, 2):
                expected_gain = sum(
                    row["reference"] * row["conditioning_gain_nats"]
                    for row in rows
                    if row["length"] == k
                )
                self.assertAlmostEqual(
                    expected_gain, summary["depths"][str(k)]["conditioning_gain_nats"]
                )
            path = p / "pilot/best.pt"
            result = score(path, [5, 6])
            self.assertAlmostEqual(result["rate"], rows[3]["direct"], places=6)
            self.assertEqual(score(path, [])["rate"], 1.0)
            for invalid in [[-1], [13], [5, 6, 7]]:
                with self.assertRaises(ValueError):
                    score(path, invalid)
            self.assertGreater(summary["depths"]["2"]["joint_kl"], 0)
            # A split run must reconstruct the same batches, masks and AdamW
            # trajectory as a single uninterrupted run.
            fit(bank, p / "first", 1, 3, 0.001, 2, 17, "mixed", False, "cpu", 1)
            fit(
                bank,
                p / "second",
                2,
                3,
                0.001,
                2,
                17,
                "mixed",
                False,
                "cpu",
                1,
                resume_from=p / "first/last.pt",
            )
            full = torch.load(p / "pilot/last.pt", weights_only=True)
            resumed = torch.load(p / "second/last.pt", weights_only=True)
            for key in ("weights", "optimizer", "draw", "masks"):
                torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
            parts["dev"][0, 0] = 0
            torch.save(data, p / "bad.pt")
            with self.assertRaises(ValueError):
                load_bank(p / "bad.pt")


if __name__ == "__main__":
    unittest.main()
