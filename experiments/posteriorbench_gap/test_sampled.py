"""Repeated-input stochastic outcomes, all fifty positions and compressed traces."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from .evaluate import evaluate, proposal_stats
from .model import Config, Estimator, masks
from .prepare import bank_digest, check_bank
from .sampled import attach, exposures, gather
from .sampled_eval import direct, joint_factors, validation_panel, live_panel
from .score import score
from .train import fit, load_bank


def tiny():
    cfg = Config(2, 48, 9, 5, 2, width=8, heads=2, depth=2)
    tok = torch.randint(0, 9, (48, 50))
    tok[:, :2] = torch.tensor([[1, 1], [1, 1], [1, 2], [2, 1]] * 12)
    tok[1, 2:] = tok[0, 2:]
    tok[2, 2] = tok[0, 2]
    tokens, idx = torch.unique(tok[:, :2], dim=0, return_inverse=True)
    tape = torch.randn(len(tokens), 2, 2, 5)
    tape[1, :, 0] = tape[0, :, 0]
    parts = {}
    for name, lo, hi in (
        ("train", 8, 16),
        ("dev", 16, 40),
        ("test", 0, 8),
        ("discovery", 40, 48),
    ):
        r = torch.arange(lo, hi)
        parts[name] = torch.stack((r, r), 1)
    data = dict(
        tokens=tok,
        tape=tape,
        prefix_index=idx,
        splits=parts,
        meta=dict(
            task="sampled50",
            prompt_id="toy",
            prompt=(5,),
            n=2,
            m=48,
            vocab=9,
            counts={k: len(v) for k, v in parts.items()},
        ),
    )
    return Estimator(cfg).eval(), data


class SampledTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(742)
        torch.set_num_threads(1)

    def test_sampled_occurrences_and_prefix_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.pt"
            for message in ("partition", "replay key", "hidden second"):
                _, bank = tiny()
                if message == "partition":
                    bank["splits"]["dev"][0, 1] = bank["splits"]["train"][0, 1]
                elif message == "replay key":
                    bank["prefix_index"][0] = 1
                else:
                    bank["tape"][1, 0, 0, 0] += 1
                torch.save(bank, path)
                with self.assertRaisesRegex(ValueError, message):
                    load_bank(path)

    def test_bank_identity_and_packed_aliases(self):
        _, bank = tiny()
        index = dict(
            meta=bank["meta"],
            bank_digest=bank_digest(bank),
            positions=2,
            offsets=torch.zeros(48, 2, dtype=torch.long),
        )
        offsets = index["offsets"]
        offsets[8] = torch.tensor([0, 4])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "residuals.f16").write_bytes(bytes(2 * 2 * 2 * 5))

            def load():
                torch.save(index, folder / "index.pt")
                return attach(bank, folder)

            load()
            for row, start, msg in (
                (0, 0, "training split"),
                (8, -1, "packed storage"),
                (8, 1, "packed storage"),
                (10, 0, "different prefixes"),
            ):
                before = offsets[row].clone()
                offsets[row] = torch.tensor([start, 4])
                with self.assertRaisesRegex(ValueError, msg):
                    load()
                offsets[row] = before
            bank["splits"]["train"] = bank["splits"]["train"].flip(0)
            with self.assertRaisesRegex(ValueError, "bank mismatch"):
                load()
            # Pre-digest artifacts retain their original metadata check.
            check_bank(bank, dict(meta=bank["meta"]))

    def test_inherited_winner_and_incompatible_history(self):
        from .audit import audit_run

        _, bank = tiny()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = dict(
                batch=2,
                lr=0.0,
                seed=7,
                depth=2,
                mode="permutation",
                no_native=True,
                device="cpu",
                interval=2,
                width=8,
            )
            fit(bank, root / "start", 2, **opts)
            opts.update(resume_from=root / "start/last.pt", inherit_history=True)
            fit(bank, root / "continued", 4, **opts)
            result = audit_run(root / "continued", bank)
            self.assertEqual((result["step"], result["sampler_step"]), (1, 4))
            winner = root / "start/best.pt"
            saved = torch.load(winner, weights_only=True)
            saved["settings"]["seed"] += 1
            torch.save(saved, winner)
            with self.assertRaisesRegex(ValueError, "logs and rates"):
                fit(bank, root / "bad", 4, **opts)
            bank["splits"]["train"] = bank["splits"]["train"].flip(0)
            with self.assertRaisesRegex(ValueError, "bank mismatch"):
                fit(bank, root / "reordered", 4, **opts)

    def test_width_changes_only_hidden_size(self):
        _, bank = tiny()
        planned = exposures(bank, 1, 4, 6157, mode="mixed")
        bank["offsets"] = torch.stack((torch.arange(48) * 48, planned), 1)
        bank["residuals"] = torch.randn(2, 48 * 48, 5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            states = []
            for width in (64, 256):
                folder = root / str(width)
                fit(
                    bank,
                    folder,
                    1,
                    4,
                    0.0006,
                    2,
                    6157,
                    "mixed",
                    False,
                    "cpu",
                    1,
                    width=width,
                )
                restored = Estimator.restore(
                    torch.load(folder / "best.pt", weights_only=True)
                )
                self.assertEqual((restored.cfg.width, restored.cfg.heads), (width, 4))
                self.assertTrue(restored.cfg.mirror_native)
                self.assertTrue(all(b.native is not None for b in restored.bwd.blocks))
                snapshot = torch.load(folder / "last.pt", weights_only=True)
                states.append((snapshot["draw"], snapshot["masks"]))
            torch.testing.assert_close(*states)
            with self.assertRaisesRegex(ValueError, "width"):
                fit(
                    bank,
                    root / "bad",
                    2,
                    4,
                    0.0006,
                    2,
                    6157,
                    "mixed",
                    False,
                    "cpu",
                    1,
                    resume_from=root / "256/last.pt",
                    width=64,
                )

    def test_resume_keeps_full_history_and_training_stream(self):
        _, bank = tiny()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = dict(
                batch=2,
                lr=0.00015,
                seed=6157,
                depth=2,
                mode="permutation",
                no_native=True,
                device="cpu",
                interval=2,
                width=8,
                warmup=2,
            )
            fit(bank, root / "short", 2, **opts)
            fit(
                bank,
                root / "resume",
                4,
                **opts,
                resume_from=root / "short/last.pt",
                inherit_history=True,
            )
            fit(bank, root / "full", 4, **opts)
            expected = json.loads((root / "full/dashboard_rates.json").read_text())
            resumed = json.loads((root / "resume/dashboard_rates.json").read_text())
            self.assertEqual(expected, resumed)
            self.assertEqual(list(resumed["test"]["scores"]), ["1", "2", "4"])
            for name in ("best.pt", "last.pt"):
                a, b = [
                    torch.load(root / sub / name, weights_only=True)
                    for sub in ("full", "resume")
                ]
                self.assertEqual(a["step"], b["step"])
                for key in ("weights", "optimizer", "draw", "masks"):
                    if key in a:
                        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)

    def test_stochastic_proposal(self):
        prior = torch.tensor([0.4, 0.6], dtype=torch.double)
        hit = prior.new_tensor([[0.25, 0.75], [0.75, 0.25]])
        logq = prior.new_tensor([[0.2, 0.8], [0.6, 0.4]]).log()
        gen = torch.Generator().manual_seed(5)
        res = proposal_stats(prior, hit, logq, 0.1, 60000, gen)
        expected = hit @ prior
        proposal = 0.9 * logq.exp() + 0.1 * prior
        exact = (hit * prior.square() / proposal).sum(1) / expected.square() - 1
        torch.testing.assert_close(res["relative_variance"], exact)
        torch.testing.assert_close(res["is_estimate"], expected, atol=0.01, rtol=0)
        res = proposal_stats(prior, hit, logq, 1, 10, gen)
        torch.testing.assert_close(
            res["relative_variance"], res["iid_relative_variance"]
        )

    def test_sampled_evaluation(self):
        model, bank = tiny()
        tokens = bank["tokens"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(bank, root / "bank.pt")
            bank = load_bank(root / "bank.pt")
            y = tokens[:8, 2:]
            lp = direct(model, y)
            torch.testing.assert_close(lp, model.log_rates(y), atol=2e-5, rtol=1e-5)
            nll = validation_panel(model, tokens[16:40])
            factors = model.log_rates(tokens[16:40, 2:])
            steps = factors.diff(dim=1, prepend=torch.zeros(24, 1))
            ix = torch.arange(24)
            self.assertAlmostEqual(
                nll,
                float(-torch.cat([steps[ix, ix], steps[ix, ix + 24]]).mean()),
                places=5,
            )
            info, rows = evaluate(model, bank, 256, 0.1, 8, save_paths=root / "p.pt")
            self.assertEqual(len(info["depths"]), 48)
            self.assertEqual(info["distinct_inputs"], 3)
            self.assertEqual(
                len(rows), sum(info["depths"][str(k)]["distinct"] for k in (1, 2, 3))
            )
            saved = torch.load(root / "p.pt", weights_only=True)
            expected = lp[:, -1] + joint_factors(model, tokens[:8]).sum(1)
            torch.testing.assert_close(saved["log_joint"], expected)
            self.assertAlmostEqual(
                info["joint_response_nats_per_token"],
                float(-expected.mean() / 50),
                places=6,
            )
            events, values = live_panel(model, bank, "test")
            self.assertEqual(len(values), len(rows))
            full, short = live_panel(model, bank, "test", through=6)
            self.assertEqual(full["events"], events["events"])
            torch.testing.assert_close(torch.tensor(short), torch.tensor(values))
            extra = full["extended"]
            self.assertEqual({len(e[0]) for e in extra["events"]}, {4, 5, 6})
            for (ids, count, train), value in zip(extra["events"], extra["values"], strict=True):
                k = len(ids)
                mask = (y[:, :k] == torch.tensor(ids)).all(1)
                self.assertEqual(count, int(mask.sum()))
                self.assertEqual(train, int((tokens[8:16, 2:2+k] == torch.tensor(ids)).all(1).sum()))
                self.assertAlmostEqual(value, float(lp[mask, k - 1][0]), places=5)
            for (event, count, train), val, row in zip(
                events["events"], values, rows, strict=True
            ):
                self.assertEqual(row["test_hits"], count)
                self.assertEqual(row["train_hits"], train)
                self.assertAlmostEqual(val, row["log_direct"], places=5)
            torch.save(
                dict(**model.snapshot(), meta=bank["meta"], step=7), root / "model.pt"
            )
            q = score(root / "model.pt", tokens[0].tolist(), True)
            self.assertAlmostEqual(q["log_joint_rate"], float(expected[0]), places=4)

    def test_trace_plan(self):
        model, bank = tiny()
        seed = 6157
        needed = exposures(bank, 100, 4, seed)
        bank["offsets"] = torch.stack([torch.arange(48) * 48, needed], 1)
        bank["residuals"] = torch.randn(2, 48 * 48, 5)
        draw = torch.Generator().manual_seed(seed + 1)
        mg = torch.Generator().manual_seed(seed + 2)
        for step in range(100):
            key = bank["splits"]["train"][torch.randint(8, (4,), generator=draw), 1]
            torch.randint(8, (4, 2), generator=draw)
            hidden = masks(model.cfg, 4, mg)
            exact = hidden.long().argmax(1)
            self.assertTrue((exact <= needed[key]).all())
            if step > 12:
                continue
            compact = gather(bank, key, hidden)
            full = torch.randn(4, 2, 50, 5)
            full[:, :, :2] = bank["tape"][bank["prefix_index"][key]]
            for j, k in enumerate(key):
                full[j, :, 2:] = bank["residuals"][:, 48 * k : 48 * k + 48]
            ids = bank["tokens"][key]
            torch.testing.assert_close(
                model(ids, hidden, full),
                model(ids, hidden, compact),
                atol=1e-5,
                rtol=1e-5,
            )
        self.assertTrue((needed[:8] == 0).all())
        self.assertTrue((needed[16:] == 0).all())
