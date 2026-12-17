"""Verify that query activations are absent on the default path, including the skip."""

import unittest
from unittest.mock import patch
import torch
from .model import Config, Estimator, ReconstructedEstimator
from .subject import SubjectConfig, Trajectory
from .evaluate import evaluate
from .qwen_grid import (
    Tokens,
    Tower,
    FixedHead,
    model_inputs,
    objective,
    objective_inputs,
    predict_states,
)
from .inference import score
from .directional import draw_spans


class NoQuery(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(91)
        self.c = Tower(
            vocab=23,
            draws=5,
            block=5,
            start=1,
            width=3,
            features=8,
            random_init=True,
            gain=1.7,
        )
        self.cfg = Config(width=32, depth=2, directional=True)
        self.table = torch.randn(23, 7)
        self.net = Estimator(
            self.c, self.cfg, token=Tokens(self.table, 32), output_size=14
        )
        torch.nn.init.normal_(self.net.readout[-1].weight, std=0.02)
        self.paths = torch.randint(23, (5, 6))
        self.paths[:, 0] = 1
        self.history = dict(
            query_activations=False,
            checkpoint_steps=torch.arange(5),
            text=self.paths,
            visible_paths=self.paths.clone(),
            features=torch.randn(5, 5, 8),
            visible_masks=draw_spans(5, 5, torch.Generator().manual_seed(7)),
            gain=1.7,
        )

    def test_forbid_query_and_future_tokens(self):
        from .inference import inputs_from_history

        self.assertFalse(hasattr(self.net, "tap_read"))
        x = inputs_from_history(self.history, "cpu")
        with self.assertRaises(ValueError):
            self.net(*x[:-1], torch.zeros(5, 5, 1, 12))
        with self.assertRaises(ValueError):
            predict_states(self.net, False, x, self.paths[:1, :-1], initial=object())
        with patch(
            "experiments.checkpoint_grid.qwen_grid.reference",
            side_effect=AssertionError,
        ), patch(
            "experiments.checkpoint_grid.qwen_grid.tower", side_effect=AssertionError
        ):
            p = self.paths[:2, :-1].clone()
            p[1] = p[0].clone()
            p[1, -1] = (p[0, -1] + 1) % 23
            for ctrl in [False, True]:
                values = predict_states(self.net, ctrl, x, p)
                torch.testing.assert_close(values[0, :4], values[1, :4])
                events = score(
                    self.net, ctrl, self.history, p, torch.tensor([[2, 3], [2, 3]])
                )
                self.assertTrue(torch.isfinite(events).all())
                self.assertEqual(events.shape, (2, 2))

    def test_labels_cannot_affect_forward(self):
        h = self.history
        initial = torch.randn(1, 5, 5, 7)
        current = torch.randn_like(initial)
        head = FixedHead(self.table * self.c.gain)
        data = (
            self.paths[None],
            h["visible_masks"][None],
            None,
            None,
            initial,
            current,
            h["text"],
            h["features"],
            head,
        )
        inputs = model_inputs(data, 0)
        output = self.net(*inputs)
        prepared = objective_inputs(data, 0, inputs)
        optimum = torch.cat([initial[0], current[0] - initial[0]], dim=-1)
        self.assertLess(objective(optimum, head, prepared).item(), 1e-10)
        objective(output, head, prepared).backward()
        self.assertTrue(torch.isfinite(self.net.readout[-1].weight.grad).all())
        initial.fill_(float("nan"))
        current.fill_(float("nan"))
        torch.testing.assert_close(output, self.net(*model_inputs(data, 0)))

    def test_byte_path_never_reads_subject_traces(self):
        c = SubjectConfig(vocab=23, block=5, start=1, width=8, layers=2, heads=2)
        subject = Trajectory.train(c, self.paths, 5)
        grid = subject.sample(5, 16, directional=True)
        with patch(
            "experiments.checkpoint_grid.evaluate.query_traces",
            side_effect=AssertionError,
        ):
            for net in (
                Estimator(c, self.cfg),
                ReconstructedEstimator(c, self.cfg, subject.records),
            ):
                self.assertTrue(torch.isfinite(net(*grid.inputs("cpu"))).all())
                report, _ = evaluate(
                    net,
                    "cumulative",
                    False,
                    subject,
                    self.paths[:2, :-1],
                    5,
                    63,
                    "cpu",
                    2,
                    1e-8,
                )
                self.assertEqual(report["all"]["n"], 46)
