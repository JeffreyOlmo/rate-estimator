"""Validate the complete visible Qwen inputs independently of model execution."""

import json
import unittest

import torch

from .data import OUT, TOKENIZER, template, safe
from .prompts import (
    ASSISTANT,
    CHOICES,
    CUE,
    END,
    EXAMPLES,
    Format,
    REFERENCE,
    SYSTEM,
    build,
    demonstrations,
    user,
)


@unittest.skipUnless(
    TOKENIZER.exists() and (OUT / "problems.jsonl").exists(),
    "Requires the archived Qwen tokenizer and prepared competition-math data",
)
class TestPrompts(unittest.TestCase):
    def test_tokenizer_and_examples(self):
        formatter = Format(TOKENIZER, 1024)
        self.assertEqual(formatter.ids(ASSISTANT), [248045, 74455, 198, 248068, 198])
        self.assertEqual(formatter.ids("\n</think>\n\nAnswer:"), CUE)
        answers = [
            str(pow(7, 35, 11)),
            str(5**3 + 3 * 3 * 5),
            str(3 * 5 * 4 * 3),
            str((20 + 21 - 29) // 2),
        ]
        for (_, choices, _, letter), gold in zip(EXAMPLES, answers):
            self.assertEqual(gold, choices["ABCD".index(letter)])
        self.assertEqual(sorted(x[3] for x in EXAMPLES), list("ABCD"))
        with self.assertRaises(ValueError):
            formatter.encode("Test <|im_end|>", list("1234"))
        with self.assertRaises(ValueError):
            formatter.encode("Too long. " * 200, list("1234"))

    def test_all_prefixes(self):
        torch.set_num_threads(1)
        source = OUT / "problems.jsonl"
        raw = {r["id"]: r for r in map(json.loads, source.read_text().splitlines())}
        example_templates = {template(row[0]) for row in EXAMPLES}
        notes = set(REFERENCE.splitlines())
        formatter = Format(TOKENIZER, 1024)
        batches = build(source, TOKENIZER)
        seen = set()
        for split, batch in batches.items():
            x = batch["x"]
            self.assertEqual(x.shape, (len(batch["id"]), 1024))
            for key in ("x", "y", "level"):
                self.assertEqual(batch[key].dtype, torch.long)
            self.assertTrue(
                (x[:, -5:] == torch.tensor([248045, 74455, 198, 248068, 198])).all()
            )
            for index, (ident, ids) in enumerate(zip(batch["id"], x.tolist())):
                r = raw[ident]
                self.assertNotIn(ident, seen)
                seen.add(ident)
                self.assertNotIn(template(r["question"]), example_templates)
                self.assertEqual(split, r["split"])
                self.assertEqual(batch["y"][index].item(), r["label"])
                self.assertEqual(batch["level"][index].item(), r["level"])
                self.assertEqual(batch["topic"][index], r["topic"])
                self.assertTrue(safe(ids + CUE))
                self.assertTrue(all(safe(CUE + [a]) for a in CHOICES))
                text = formatter.tokenizer.decode(ids, skip_special_tokens=False)
                # Every token must be genuine text or a chat delimiter.
                self.assertEqual(ids, formatter.ids(text))
                target = user(r["question"], r["choices"]) + ASSISTANT
                ref, body = text.split(END, 1)
                self.assertEqual(body, demonstrations() + target)
                self.assertTrue(ref.startswith(SYSTEM))
                lines = ref[len(SYSTEM) :].splitlines()
                self.assertTrue(lines)
                self.assertEqual(len(lines), len(set(lines)))
                self.assertTrue(set(lines) <= notes)
        self.assertEqual(seen, set(raw))
