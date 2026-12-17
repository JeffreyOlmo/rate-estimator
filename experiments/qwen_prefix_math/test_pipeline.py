"""Check inter-stage files, chronological sampling and convergence gating on CPU."""

from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from . import bank, benchmark, compute, estimate, eval_math, fit
from .reader import ReaderConfig
from .subject import Subject
from .test_subject import _SumLM


class _Host:
    def __getattr__(self, name):
        return getattr(torch, name)

    def Generator(self, **kwargs):
        return torch.Generator()


def _tiny_cfg(**kw):
    return ReaderConfig(
        **kw,
        width=16,
        heads=2,
        depth=2,
        history=3,
        prefix_group=4,
        continuation_group=2,
    )


def _brief(**kwargs):
    return replace(
        fit.FitConfig(**kwargs),
        steps=8,
        check=2,
        min_steps=6,
        patience=2,
        min_delta=100.0,
        warmup=1,
    )


def _generation(batch, prefix, steps, cue, repeats, *args, **kwargs):
    # Artificial prices keep the fixture small. The real pricing implementation
    # is checked independently against the PyTorch matrix operation counter.
    return batch * repeats * 500_000


class PipelineTest(TestCase):
    def test_chronology_and_files(self):
        torch.manual_seed(8181)
        torch.set_num_threads(1)
        subj = Subject(_SumLM(vocab=31), rank=3)
        panels = {
            name: dict(
                x=torch.randint(0, 31, (n, 8)),
                y=torch.arange(n) % 4,
                level=torch.arange(n) // 16 % 2 + 4,
                topic=["t"] * n,
                id=[name + str(i) for i in range(n)],
                choices=[[0, 1, 2, 3]] * n,
            )
            for name, n in dict(offline=64, valid=8, train=32, test=32).items()
        }
        config = bank.Bank(
            prefix=8, reasoning=4, updates=4, per_step=8, validation=2, train=2, rank=3
        )
        events = []
        generated_at = []
        generate = subj.generate

        def tracked(*args, **kwargs):
            generated_at.append(bank.cpu_state(subj))
            return generate(*args, **kwargs)

        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            parent = Path(tmp) / "bank"
            out = Path(tmp) / "paired"
            parent.mkdir()
            out.mkdir()

            def swap(target, name, value):
                ctx.enter_context(patch.object(target, name, value))

            swap(bank, "torch", _Host())
            swap(torch.Tensor, "cuda", lambda self: self)
            swap(torch.nn.Module, "cuda", lambda self: self)
            swap(Subject, "load", lambda **kwargs: subj)
            swap(subj, "generate", tracked)
            swap(bank, "CUE", [5, 6])
            swap(bank, "CHOICES", [1, 2, 3, 4])
            swap(bank, "load_inputs", lambda bc: panels)
            swap(benchmark, "load_inputs", lambda bc: panels)
            swap(estimate, "FitConfig", _brief)
            swap(estimate, "ReaderConfig", _tiny_cfg)
            swap(eval_math, "BOOTSTRAPS", 48)
            swap(compute, "generate", _generation)
            swap(compute, "replay", lambda n, *a, **kw: n * 20000)
            bank.run(parent, events.append, config)
            data, cfg = estimate.open_bank(parent)
            self.assertEqual(len(generated_at), config.updates + 1)
            for expected, actual in zip(
                [data["initial"], *data["versions"]], generated_at
            ):
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            for a, b in zip(generated_at, generated_at[1:]):
                self.assertFalse(torch.equal(a["up.weight"], b["up.weight"]))
            estimate.run(out, parent, events.append)
            self.assertEqual(len(generated_at), config.updates + 1)
            self.assertTrue(benchmark.require_fit(out)["converged"])
            plan = benchmark.Plan(n=32, batch=4, eval_batch=16)
            benchmark.run(out, out, events.append, plan)
            result = json.loads((out / "comparison.json").read_text())
            self.assertIn("recursive_1759-fixed_1759", result["paired"])
            self.assertIn("fixed-start_majority@4", result["paired"])
            self.assertEqual(len(result["curve"]), 14)
            self.assertEqual(len(json.loads((out / "transfer.json").read_text())), 4)
            self.assertEqual(len(json.loads((out / "questions.json").read_text())), 32)
            self.assertEqual(
                max(p["flops_per_problem"] for p in result["curve"]), 2_000_000
            )
