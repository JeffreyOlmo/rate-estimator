"""Offline exercise of the same shard download, strict load, scoring and edit paths."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save
import torch

from experiments.posteriorbench_gap import checkpoint as cp
from experiments.posteriorbench_gap.score import reference, score
from experiments.qwen_rate_edit import edit, rare
from rate_estimator import Config, PromptEstimator, load_mirror


class PublicCheckpoint(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.dest = self.folder / "mirror"
        self.prompts = ["wc_1852", "wc_0309"]
        self.net = PromptEstimator(
            Config(2, 3, 12, 8, 2, width=8, depth=2), self.prompts
        ).eval()
        info = self.net.snapshot()
        tensors = list(info.pop("weights").items())
        files = []
        self.assets = {}
        for i in range(2):
            raw = save(dict(tensors[i::2]))
            name = f"test-{i}.safetensors"
            self.assets[cp.URL + name] = raw
            files.append(
                dict(name=name, size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            )
        info.update(
            files=files,
            prompts=self.prompts,
            settings=dict(prompts=self.prompts, task="sampled50"),
            step=42,
        )
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(cp, "MANIFEST", info))
        self.request = stack.enter_context(
            patch.object(
                cp,
                "urlopen",
                side_effect=lambda url, **kw: io.BytesIO(self.assets[url]),
            )
        )
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        cp.download(self.dest)

    def test_scores_and_comparison(self):
        cp.download(self.dest)
        self.assertEqual(self.request.call_count, 2)
        net = load_mirror("wc_0309", self.dest)
        self.net.active = 1
        q = torch.tensor([[1, 2]])
        self.assertEqual(net.active, 1)
        torch.testing.assert_close(net.log_rates(q), self.net.log_rates(q))
        result = score(self.dest, [1, 2], prompt="wc_0309")
        self.assertEqual(result["step"], 42)
        self.assertAlmostEqual(
            result["rate"], float(self.net.log_rates(q)[0, -1].exp())
        )
        self.assertEqual(reference("wc_0346", [264, 25450])["hits"], 144911)
        self.assertIsNone(reference("wc_0346", [264, 31838])["rate"])

    def test_bad_shard(self):
        path = self.dest / "test-0.safetensors"
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            cp.download(self.dest, verify_only=True)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_mirror("wc_0309", self.dest)
        (self.dest / "cursor.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "separate directory"):
            cp.download(self.dest)

    def test_edits_need_no_training_volume(self):
        with (
            patch.object(edit, "SOURCE", self.folder),
            patch.object(edit, "DEVICE", "cpu"),
            patch.object(edit, "checked_material", return_value={}),
            patch.object(edit, "corpus", return_value={}),
        ):
            net, banks, meta = edit.read_mirror()
            self.assertEqual(set(banks), set(self.prompts))
            self.assertEqual(net.prompts, tuple(self.prompts))
            old = self.folder / "previous.json"
            old.write_text(json.dumps(dict(**meta, training={})))
            self.assertEqual(rare.restore()[2], meta)
            old.write_text(json.dumps(dict(meta, step=12)))
            with self.assertRaisesRegex(ValueError, "Different checkpoint"):
                rare.restore()
