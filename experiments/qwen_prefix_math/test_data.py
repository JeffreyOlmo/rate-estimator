"""Verify the synthetic four-choice conversion against original source rows."""

from collections import Counter
import json
import random
import re
import unittest

from . import data


class TestMathData(unittest.TestCase):
    def test_ambiguous_answers_and_hidden_material(self):
        row = dict(problem="How many?", level="Level 5", solution=r"\boxed{17}")
        self.assertEqual(data.extract(row), ("How many?", 5, "17"))
        for solution in (
            r"\boxed{2} and \boxed{3}",
            r"\boxed{\frac12}",
            r"\boxed{9.5}",
        ):
            self.assertIsNone(data.extract(dict(row, solution=solution)))
        for question in ("[asy] ...", "See the figure", "A <|text|> marker"):
            self.assertIsNone(data.extract(dict(row, problem=question)))
        self.assertFalse(data.safe([1, 21826, 1636, 2]))
        self.assertTrue(data.safe([21826, 1, 1636]))

    def test_quartet(self):
        xs = [
            dict(id=str(i), answer=v, level=5)
            for i, v in enumerate(["1", "2", "3", "4"] * 3)
        ]
        result = data.grouped(xs, random.Random(64))[5]
        self.assertEqual(len(result), 3)
        for group in result:
            self.assertEqual(len({tuple(r["choices"]) for r in group}), 1)
            self.assertEqual(Counter(r["label"] for r in group), Counter(range(4)))
            for r in group:
                self.assertEqual(r["choices"][r["label"]], str(1 + int(r["id"]) % 4))

    @unittest.skipUnless(
        (data.OUT / "test.parquet").exists(),
        "Run from the repository with raw MATH data",
    )
    def test_every_original_question_and_label(self):
        import pyarrow.parquet as pq

        rows_file = data.OUT / "problems.jsonl"
        manifest = json.loads((data.OUT / "manifest.json").read_text())
        self.assertEqual(data.digest(rows_file), manifest["sha256"])
        rows = [json.loads(s) for s in rows_file.read_text().splitlines()]
        self.assertEqual(len(rows), manifest["rows"])
        data.audit(rows)
        sources = {}
        for split, expected in data.SHA256.items():
            path = data.OUT / f"{split}.parquet"
            self.assertEqual(data.digest(path), expected)
            sources[split] = pq.read_table(path, use_threads=False).to_pylist()
        for r in rows:
            split, index = r["id"].split("-")
            raw = sources[split][int(index)]
            self.assertEqual(r["question"], raw["problem"].strip())
            self.assertEqual(r["level"], int(raw["level"].split()[-1]))
            self.assertEqual(r["topic"], raw["type"])
            answers = re.findall(r"\\boxed\{([^{}]+)\}", raw["solution"])
            self.assertEqual(answers, [r["choices"][r["label"]]])
