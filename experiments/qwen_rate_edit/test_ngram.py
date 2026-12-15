"""Tests with no assets or GPU for the public deterministic editor."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import ngram_cli
from .exact import context_mass, event_law, head_fisher
from .ngram import fit_ngram, measure_ngram, NgramEdit, _capture
from .ngram_qwen import _readout_problem


class NgramTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model, self.spec = ngram_cli.demo()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "edit.safetensors"

    def measure(self):
        return torch.tensor(
            measure_ngram(
                self.model, **{k: v for k, v in self.spec.items() if k != "factors"}
            ),
            dtype=torch.float64,
        )

    def test_marginal_is_not_mean_log_probability(self):
        self.spec.update(prefix=[7, 11])
        ref = []
        for row in self.spec["histories"]:
            h = torch.tensor([row + [7, 11]])
            p = self.model(h).logits[0].softmax(-1)
            prefix = p[-3, 7] * p[-2, 11]
            ref.append(torch.cat([p[-1, [8, 9, 10]] * prefix, prefix[None]]))
        expected = (
            torch.tensor(self.spec["weights"], dtype=torch.float64)
            @ torch.stack(ref).double()
            / 7
        )
        torch.testing.assert_close(self.measure(), expected, atol=0, rtol=2e-6)
        obj = fit_ngram(self.model, **self.spec)
        with obj.applied(self.model):
            actual = self.measure()
        torch.testing.assert_close(
            actual / expected,
            torch.tensor([1.5, 0.7, 1.0, 1.0], dtype=torch.float64),
            atol=3e-6,
            rtol=0,
        )

    def test_global_untied_reversible_edit(self):
        model = self.model
        obj = fit_ngram(model, **self.spec)
        before = model.embedding.weight.detach().clone()
        seq = torch.tensor([[8, 1, 12, 4, 6]])
        baseline = model(seq).logits.detach()
        with self.assertRaisesRegex(RuntimeError, "test exit"):
            with obj.applied(model):
                self.assertIs(model.proj.weight, model.embedding.weight)
                self.assertTrue(torch.equal(before, model.embedding.weight))
                edited = before.clone()
                edited[obj.ids] += obj.delta
                h = model.embedding(seq).cumsum(1).tanh()
                torch.testing.assert_close(model(seq).logits, h @ edited.T)
                with self.assertRaisesRegex(RuntimeError, "already active"):
                    with obj.applied(model):
                        pass
                raise RuntimeError("test exit")
        self.assertTrue(torch.equal(model(seq).logits, baseline))
        self.assertFalse(model.proj._forward_hooks)
        with torch.no_grad():
            model.proj.weight[7] += 1
        with self.assertRaisesRegex(ValueError, "Wrong base"):
            with obj.applied(model):
                pass

    def test_portable(self):
        obj = fit_ngram(self.model, **self.spec)
        obj.save(self.path)
        v = NgramEdit.load(self.path)
        self.assertEqual(obj.info, v.info)
        self.assertTrue(torch.equal(obj.delta, v.delta))
        with self.assertRaises(FileExistsError):
            obj.save(self.path)
        with safe_open(str(self.path), framework="pt") as f:
            metadata = f.metadata()
        bad = self.path.with_name("bad.safetensors")
        save_file({"delta": v.delta + 1}, str(bad), metadata=metadata)
        with self.assertRaisesRegex(ValueError, "hash"):
            NgramEdit.load(bad)

    def test_invalid_requests(self):
        for change in [
            dict(endings=[8, 9, 8]),
            dict(prefix=[]),
            dict(prefix=[13]),
            dict(histories=[[]]),
            dict(factors=[0, 1]),
            dict(factors=[1e8, 1]),
            dict(weights=[0, 1, 1, 2]),
            dict(factors=[float("nan"), 1]),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_ngram(self.model, **(self.spec | change))
        self.assertFalse(self.model.proj._forward_hooks)

    def test_history_mass(self):
        a = _capture(self.model, [[1, 2], [3]], [7, 11], [8, 9, 10], [1, 2], 1)
        b = _capture(self.model, [[1, 2], [3], [3]], [7, 11], [8, 9, 10], None, 8)
        torch.testing.assert_close(a.base, b.base, atol=0, rtol=3e-6)
        torch.testing.assert_close(
            head_fisher(a.h0.double(), a.p0, a.mass),
            head_fisher(b.h0.double(), b.p0, b.mass),
            rtol=1e-5,
            atol=1e-8,
        )
        self.assertAlmostEqual(float(a.mass.sum()), 1)
        self.assertAlmostEqual(
            float(a.mass[2] / a.mass[0]), float(a.p0[0, 0] * a.p0[1, 1])
        )

    def test_qwen_context_mass(self):
        paths = {"a": torch.tensor([[0, 1, 2]]), "b": torch.tensor([[3, 4], [5, 6]])}
        counts = {
            "a": torch.ones(1, dtype=torch.double),
            "b": torch.tensor([0.25, 0.75], dtype=torch.double),
        }
        other = [(torch.tensor([7, 8]), torch.tensor([0.1, 0.6], dtype=torch.double))]
        mass = context_mass(
            paths, counts, other, torch.full((9,), 0.5), torch.full((9,), 0.25)
        )
        expected = torch.tensor(
            [1, 0.5, 0.125, 0.25, 0.125, 0.75, 0.375, 0.1, 0.6], dtype=torch.double
        )
        torch.testing.assert_close(mass, expected / expected.sum())
        idx, law = event_law(paths, counts, None, 1)
        self.assertEqual(idx.tolist(), [[0, 1], [3, 4], [5, 6]])
        self.assertEqual(law.tolist(), [0.5, 0.125, 0.375])
        # The streamed softmax must include every unedited vocabulary entry.
        g = torch.Generator().manual_seed(5)
        model = SimpleNamespace(
            lm=SimpleNamespace(norm=torch.nn.Identity()),
            orig=torch.randn(5, 3, generator=g),
            embedding=torch.randn(24150, 5, generator=g),
        )
        r, x = torch.randn(9, 5, generator=g), torch.randn(9, 3, generator=g)
        p = ((r + x @ model.orig.T) @ model.embedding.T).softmax(-1)
        problem = _readout_problem(
            model,
            (r, x, paths, counts, other),
            dict(prefix=[264], tails=[7, 8, 9], prompt=None),
        )
        torch.testing.assert_close(problem.p0, p[:, [264, 7, 8, 9]].double())
        torch.testing.assert_close(
            problem.mass, context_mass(paths, counts, other, p[:, 264], p[:, 24142])
        )

    def test_cli(self):
        def command(*args):
            parser = argparse.ArgumentParser()
            ngram_cli.register(parser)
            with redirect_stdout(io.StringIO()) as f:
                ngram_cli.run(parser.parse_args(list(map(str, args))))
            return json.loads(f.getvalue())

        data = command("demo", "--out", self.path)
        self.assertEqual(data["arm"], "output")
        self.assertEqual(command("check", self.path)["replay"], data["replay"])
        spec = self.path.with_suffix(".json")
        spec.write_text(json.dumps(self.spec))
        out = self.path.with_name("custom.safetensors")
        with patch.object(ngram_cli, "_model", return_value=self.model):
            fitted = command("fit", "--spec", spec, "--out", out, "--factors", 1.2, 0.9)
            self.assertAlmostEqual(fitted["replay"]["ratios"][0], 1.2, places=5)
            self.assertEqual(
                fitted["replay"], command("check", out, "--histories", spec)["replay"]
            )
            with self.assertRaises(FileExistsError):
                command("fit", "--spec", spec, "--out", out)
