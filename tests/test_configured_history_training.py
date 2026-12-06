import json
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from rate_estimator.config import HistoryTraining
from rate_estimator.train import fit


class WholeSequenceTest(unittest.TestCase):
    def test_configured_models_and_jsonl_supervise_every_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            tok = Tokenizer(
                models.WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]")
            )
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            PreTrainedTokenizerFast(
                tokenizer_object=tok, unk_token="[UNK]"
            ).save_pretrained(models_dir)
            for name, width in [("source", 8), ("subject", 12)]:
                model = GPT2LMHeadModel(
                    GPT2Config(
                        vocab_size=3, n_positions=8, n_embd=width, n_layer=1, n_head=2
                    )
                )
                model.save_pretrained(models_dir / name)
            docs = root / "documents.jsonl"
            docs.write_text(
                "".join(json.dumps({"text": f"a b a b {i}"}) + "\n" for i in range(100))
            )
            inputs = {
                k: {"model": str(models_dir / n)}
                for k, n in [("pretrainer", "source"), ("subject", "subject")]
            }
            inputs["tokenization"] = dict(tokenizer=str(models_dir), window=5)
            cfg = HistoryTraining(width=8, histories=2, eval_groups=1)
            for step in (1, 2):
                fit(
                    root / "run",
                    docs,
                    step,
                    42,
                    resume=step > 1,
                    training=cfg,
                    inputs=inputs,
                )
            manifest = json.loads((root / "run/manifest.json").read_text())
            self.assertEqual(manifest["cut_positions"], 4)
            self.assertEqual(manifest["config"]["source_width"], 8)
            self.assertEqual(manifest["config"]["subject_width"], 12)
            metrics = json.loads((root / "run/terminal-calibration.json").read_text())
            self.assertEqual(metrics["pile"]["all"]["empirical_draws"], 8)
            labels = torch.load(root / "run/native-winners/0.pt", weights_only=True)
            self.assertEqual(tuple(labels.shape), (100, 5))
