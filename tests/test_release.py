"""Exercise the public training, checkpoint, asset and edit entry points on CPU."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from rate_estimator import Config, PromptEstimator
from rate_estimator.assets import read_bank
from rate_estimator.cli import main
from experiments.interpreter_study.behaviors import BEHAVIORS
from experiments.posteriorbench_gap.material import BANK, content_hash, verify_file


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        torch.set_num_threads(1)

    def cli(self, *args):
        with patch.object(sys, "argv", ["rate-estimator", *map(str, args)]):
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                main()
        return stdout.getvalue()

    def test_end_to_end(self):
        run = self.root / "demo"
        self.cli("demo", "--out", run, "--steps", 2)
        other = self.root / "second"
        self.cli(
            "train",
            "--bank",
            run / "bank.pt",
            "--out",
            other,
            "--steps",
            3,
            "--batch",
            16,
            "--width",
            16,
            "--lr",
            0.003,
            "--resume-from",
            run / "fit/last.pt",
        )
        result = json.loads(self.cli("score", "--run", other, 1, 0))
        self.assertEqual(result["step"], 3)
        a, b = result["conditional_probabilities"]
        self.assertAlmostEqual(a * b, result["rate"])
        with self.assertRaises(FileExistsError):
            self.cli("demo", "--out", run, "--steps", 1)

    def test_mirror_uses_dev_winner(self):
        model = PromptEstimator(Config(2, 3, 12, 8, 2, width=8, depth=2), ["a", "b"])
        snapshot = dict(
            **model.snapshot(),
            prompts=model.prompts,
            step=10,
            settings={"task": "sampled50", "prompts": model.prompts},
        )
        active = self.root / "a.pt"
        torch.save(dict(best_snapshot=snapshot, step=20), active)
        (self.root / "cursor.json").write_text(
            json.dumps(dict(slot="a", size=active.stat().st_size, step=20, best=10))
        )
        result = json.loads(self.cli("score", "--run", self.root, "--prompt", "b", 1))
        self.assertEqual(result["step"], 10)
        model.active = 1
        self.assertAlmostEqual(
            result["rate"], float(model.log_rates(torch.tensor([[1]])).exp())
        )
        with self.assertRaises(ValueError):
            self.cli("score", "--run", self.root, "--prompt", "unknown", 1)

    def test_public_archive(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        fields = dict(row=[0, 1, 2], token_ids=[[1], [2], [3]])
        for name in BEHAVIORS:
            fields[name] = [False, False, name == sorted(BEHAVIORS)[0]]
        shard = self.root / "data.parquet"
        pq.write_table(pa.table(fields), shard)
        bank = read_bank(shard, [42], {1}, count=2)
        self.assertEqual(bank["row_ids"], [0, 2])
        self.assertEqual(bank["responses"], [[1], [3]])
        self.assertEqual(bank["labels"][1].tolist(), [True] + [False] * 6)
        digest = content_hash(bank)
        name = BANK + "/a.pt"
        expected = {name: "different-serialization", "content/" + name: digest}
        path = self.root / "a.pt"
        torch.save(bank, path)
        self.assertEqual(verify_file(path, name, expected), digest)
        bank["row_ids"][1] += 1
        torch.save(bank, path)
        with self.assertRaises(ValueError):
            verify_file(path, name, expected)

    def test_local_edit_routes(self):
        for group, stage, func in [
            ("classifier", "train", "pb_classifier_edit.rates.train"),
            ("classifier", "check", "pb_classifier_edit.check.report"),
            ("prefix", "report", "qwen_rate_edit.report.summarize"),
        ]:
            with patch("experiments." + func) as target:
                self.cli("edit", group, stage)
                target.assert_called_once_with()

    def test_whole_model_reconstruction(self):
        from safetensors.torch import save_file
        from experiments.pb_classifier_edit.check_wide import install
        from experiments.pb_classifier_edit.wide import digest, pack

        with patch("experiments.pb_classifier_edit.check_wide.main") as verify:
            self.cli("edit", "classifier", "check_wide")
            verify.assert_called_once_with(["all"])
        model = torch.nn.Module()
        model.embed_tokens = torch.nn.Embedding(3, 4)
        original = torch.arange(12, dtype=torch.float32).view(3, 4)
        edited = original * 0.9 + 0.01
        (self.root / "qwen").mkdir()
        key = "embed_tokens.weight"
        shard = self.root / "qwen/model.safetensors-00001-of-00001.safetensors"
        save_file({"model.language_model." + key: original.bfloat16()}, shard)
        parts = []
        for i, (before, after) in enumerate(zip(original, edited)):
            packed = pack(before, after)
            (self.root / f"delta-{i:03d}.bin").write_bytes(packed)
            parts.append([i, 0, len(packed), before.numel()])
        meta = {
            key: dict(
                shape=list(original.shape),
                parts=parts,
                hashes=[digest(original), digest(edited)],
            )
        }
        (self.root / "weights.json").write_text(json.dumps(meta))
        weight = install(model, self.root, self.root)
        self.assertIs(weight, model.embed_tokens.weight)
        self.assertTrue(torch.equal(weight, edited))

    def test_no_implicit_cloud_job(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli("edit", "prefix", "launch")

    def test_ngram_dispatch(self):
        from rate_estimator import NgramEdit

        dest = self.root / "demo.safetensors"
        result = json.loads(self.cli("edit", "ngram", "demo", "--out", dest))
        self.assertEqual(result["arm"], "output")
        self.assertEqual(
            json.loads(self.cli("edit", "ngram", "check", dest))["replay"],
            result["replay"],
        )
        patch_obj = NgramEdit.load(dest)
        with patch(
            "experiments.qwen_rate_edit.ngram_cli.fit_case", return_value=patch_obj
        ) as local, patch(
            "experiments.qwen_rate_edit.ngram_modal.launch", return_value=patch_obj
        ) as remote:
            self.cli(
                "edit",
                "ngram",
                "fit",
                "--case",
                "tools",
                "--out",
                self.root / "local.safetensors",
            )
            local.assert_called_once()
            remote.assert_not_called()
            self.cli(
                "edit",
                "ngram",
                "fit",
                "--case",
                "stress",
                "--arm",
                "joint",
                "--launch",
                "--out",
                self.root / "remote.safetensors",
            )
            self.assertEqual(remote.call_args.args, ("stress",))
            self.assertEqual(remote.call_args.kwargs["arm"], "joint")

    def test_published_ngram_case_metadata(self):
        from experiments.qwen_rate_edit.ngram_qwen import CASES, PRESETS

        root = (
            Path(__file__).resolve().parents[1]
            / "results/qwen-rate-edit-20261215/exact"
        )
        self.assertEqual(set(CASES), {"tools", "phones", "stress", "common"})
        for name, case in CASES.items():
            record = json.loads((root / name / "result.json").read_text())
            self.assertEqual(record["training_contexts"], 15609)
            self.assertEqual(PRESETS["prompts"], record["prompts"])
            for field in case.keys() - {"rows_sha256"}:
                self.assertEqual(record[field], case[field])
