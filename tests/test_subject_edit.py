import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from rate_estimator.model import RateEstimator
from rate_estimator.subject_edit import (
    bos_logits,
    edit_objective,
    native_winners,
    paired_metrics,
    run,
    selected_offsets,
)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_out = nn.Parameter(torch.eye(8))

    def forward(self, x):
        return x @ self.W_out


class TinySubject(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = {"d_vocab": 7}
        self.embed = nn.Embedding(7, 8)
        self.pos_embed = nn.Embedding(7, 8)
        block = nn.Module()
        block.attn_only = False
        block.ln1, block.ln2 = nn.Identity(), nn.Identity()
        block.attn, block.mlp = nn.Linear(8, 8), MLP()
        self.blocks = nn.ModuleList([block])
        self.ln_final = nn.LayerNorm(8)
        self.unembed = nn.Linear(8, 7)


class SubjectEditTests(unittest.TestCase):
    def test_conditional_preservation_and_mean_rate(self):
        ref = torch.tensor([[0.1, 0.3, 0.6], [0.4, 0.3, 0.3]]).log()
        new = torch.tensor([[0.01, 0.33, 0.66], [0.2, 0.4, 0.4]]).log()
        loss, drift = edit_objective(new, ref, 0, 0.006)
        torch.testing.assert_close(drift, torch.zeros_like(drift), atol=1e-6, rtol=0)
        torch.testing.assert_close(loss, torch.tensor(0.21 / 0.5).log())
        # Equal and opposite changes cannot cancel between offsets.
        swapped = torch.tensor([[0.1, 0.4, 0.5], [0.4, 0.2, 0.4]]).log()
        _, drift = edit_objective(swapped, ref, 0, 0.006)
        self.assertTrue(drift.gt(0).all())

    def test_offsets_and_empirical_metrics(self):
        self.assertEqual(selected_offsets("3,1", 3), (3, 1))
        self.assertEqual(selected_offsets("all", 3), (1, 2, 3))
        for bad in ("0", "4", "1,1", ""):
            with self.assertRaises(ValueError):
                selected_offsets(bad, 3)
        row = paired_metrics(
            torch.tensor([0, 1, 2, 1]), torch.tensor([2, 1, 1, 2]), 3, 0
        )
        self.assertEqual(
            (row["removed"], row["introduced"], row["changed_winners"]), (1, 0, 3)
        )
        self.assertAlmostEqual(row["nonquery_tv"], 1 / 6)

    def test_one_step_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "old.pt"
            torch.save({"supervision": "next_token"}, p)
            with self.assertRaisesRegex(ValueError, "all_future_tokens"):
                run(p, temp, Path(temp) / "edit", bos_id=1, query=3, offsets="1")

    @unittest.skipUnless(
        RateEstimator.architecture == "rate-estimator-subject-histories-v2",
        "integration requires the all-future trainer checkout",
    )
    def test_checkpoint_to_edited_subject_and_fixed_panel(self):
        torch.manual_seed(37)
        subject = TinySubject()
        estimator = RateEstimator(8, 4, 7, width=8, heads=2, horizon=4)
        initial = {k: v.detach().clone() for k, v in subject.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "latest.pt"
            torch.save(
                dict(
                    config=estimator.config,
                    architecture=estimator.architecture,
                    model=estimator.state_dict(),
                    supervision="all_future_tokens",
                    update=32,
                ),
                path,
            )
            x = torch.tensor([[1, 2], [1, 3], [1, 5]])
            torch.save({2: x}, folder / "panel.pt")
            control = native_winners(subject, x, 1)
            seen = []
            hook = subject.embed.register_forward_pre_hook(
                lambda _, args: seen.append(args[0].clone())
            )
            frozen = {k: v.detach().clone() for k, v in estimator.state_dict().items()}
            loaded = []
            load = RateEstimator.from_checkpoint

            def restore(*args, **kwargs):
                loaded.append(load(*args, **kwargs))
                return loaded[-1]

            with patch("rate_estimator.subject_edit.Decoder") as decoder, patch.object(
                RateEstimator, "from_checkpoint", side_effect=restore
            ) as loader:
                decoder.return_value.model = subject
                report = run(
                    path,
                    folder,
                    folder / "edit",
                    bos_id=1,
                    query=3,
                    offsets="2",
                    steps=4,
                    lr=0.01,
                    panel=folder / "panel.pt",
                    device="cpu",
                )
                loader.assert_called_once()
            hook.remove()
            self.assertTrue(all(x.tolist() == [[1]] for x in seen[1:-1]))
            self.assertEqual([r["step"] for r in report["estimated"]], list(range(5)))
            after = torch.load(folder / "edit" / "subject.pt", weights_only=True)
            self.assertEqual(
                [
                    k
                    for k, v in after["weights"].items()
                    if not torch.equal(v, initial[k])
                ],
                ["blocks.0.mlp.W_out"],
            )
            actual = native_winners(subject, x, 1)
            self.assertEqual(report["native"][2], paired_metrics(control, actual, 7, 3))
            saved = json.loads((folder / "edit" / "edit.json").read_text())
            self.assertEqual(saved["offsets"], [2])
            # Verify the chosen trained offset is read directly at BOS and its gradient reaches the subject.
            baseline_model = TinySubject()
            baseline_model.load_state_dict(initial)
            before = bos_logits(estimator, baseline_model, torch.tensor([[1]]), (1, 2))
            self.assertFalse(torch.equal(before[0], before[1]))
            self.assertAlmostEqual(
                before[1].softmax(-1)[3].item(),
                report["estimated"][0]["query_rates"][0],
            )
            self.assertTrue(
                all(
                    torch.equal(v, frozen[k]) for k, v in loaded[0].state_dict().items()
                )
            )
            self.assertFalse(
                any(
                    p.requires_grad or p.grad is not None
                    for p in loaded[0].parameters()
                )
            )
