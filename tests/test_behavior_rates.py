import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import GPT2Config, GPT2LMHeadModel

from rate_estimator.behavior import (
    behavior_loss,
    behavior_rates,
    change_of_law,
    predict,
)
from rate_estimator.config import HistoryTraining
from rate_estimator.data import Decoder
from rate_estimator.model import RateEstimator
from rate_estimator.train import fit


class BehaviorTests(unittest.TestCase):
    def test_exact_change_of_law_and_loss_gradients(self):
        # The same supplied prompt is sampled at different rates. The two rows
        # enumerate its event/non-event continuations under the proposal.
        r = torch.tensor([[0.8, 0.5], [0.8, 0.5]], dtype=torch.double).log()
        q = torch.tensor([[0.2, 0.01], [0.2, 0.99]], dtype=torch.double).log()
        p = torch.tensor([[0.6, 0.1], [0.6, 0.9]], dtype=torch.double).log()
        y = torch.tensor([[1.0], [0.0]], dtype=torch.double)
        base, hybrid = change_of_law(r, q, p)
        self.assertAlmostEqual((base * y).sum().item() / base.sum().item(), 0.01)
        self.assertAlmostEqual((hybrid * y).sum().item() / hybrid.sum().item(), 0.1)
        self.assertAlmostEqual(base.mean().item(), 0.25)
        logit = lambda x: torch.tensor(x, dtype=torch.double).logit()
        scores = torch.stack((logit(0.01), logit(0.1) - logit(0.01))).requires_grad_()
        loss, _ = behavior_loss(
            scores.expand(2, 1, 2), y, r, q, p, torch.tensor([2, 2]), transfer=True
        )
        loss.mean().backward()
        torch.testing.assert_close(
            scores.grad, torch.zeros_like(scores.grad), atol=1e-7, rtol=0
        )
        b, m, t = behavior_rates(scores, True)
        self.assertAlmostEqual(b.item(), 0.01)
        self.assertAlmostEqual(m.item(), 10)
        self.assertAlmostEqual(t.item(), 0.1)
        self.assertEqual(behavior_rates(scores[:1], False)[1].item(), 1.0)

    def test_training_resume_and_prefix_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            GPT2LMHeadModel(
                GPT2Config(vocab_size=4, n_positions=8, n_embd=8, n_layer=1, n_head=2)
            ).save_pretrained(root / "lm")
            tokens = torch.arange(120).reshape(30, 4) % 4
            hashes = torch.zeros(30, 32, dtype=torch.uint8)
            hashes[:, 7] = torch.arange(30, dtype=torch.uint8)
            names = ["event"]
            (root / "manifest.json").write_text(
                json.dumps(dict(window=4, parts=["part"], behaviors=names))
            )
            save_file(
                dict(
                    tokens=tokens,
                    document_sha256=hashes,
                    behavior_labels=(torch.arange(30)[:, None] % 2),
                    lengths=2 + torch.arange(30) % 3,
                    log_r=torch.full((30, 4), -1.4),
                ),
                root / "part",
            )
            spec = dict(model=str(root / "lm"))
            behavior = dict(
                names=names, proposal="log_r", base="pretrainer", target="log_r"
            )
            inputs = dict(subject=spec, pretrainer=spec, behavior=behavior)
            for n in (1, 2):
                fit(
                    root / "run",
                    root,
                    n,
                    33,
                    inputs=inputs,
                    training=HistoryTraining(width=8, histories=2, eval_groups=1),
                    resume=n > 1,
                )
            cp = torch.load(root / "run/latest.pt", weights_only=True)
            model = RateEstimator.from_checkpoint(cp)
            decoder = Decoder(spec, "cpu")
            v = predict(model, decoder, decoder, [0, 1], cp["behavior"])["event"]
            self.assertAlmostEqual(
                v["base_rate"] * v["rate_multiplier"], v["target_rate"]
            )
            self.assertTrue(0 < v["target_rate"] < 1)
