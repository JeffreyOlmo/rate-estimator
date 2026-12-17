"""Small deterministic checks with no corpus or network dependency."""

import math
from dataclasses import replace
import unittest

import torch

from .evaluate import evaluate, held_out, log_events, metrics, sweep
from .model import Config, Estimator, OBJECTIVES, mixed_attention, loss
from .subject import SubjectConfig, Trajectory, stratified, trace
from .directional import draw_spans, hidden_draws, stream_attention


class GridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = SubjectConfig(
            vocab=9, start=1, width=8, layers=2, heads=2, block=6, draws=5, lr=0.1
        )
        cls.text = torch.randint(
            0, 9, (7, 7), generator=torch.Generator().manual_seed(7)
        )
        cls.subject = Trajectory.train(cls.c, cls.text, 12)
        cls.grid = cls.subject.sample(5, 27)

    def net(self):
        torch.manual_seed(15)
        net = Estimator(self.c, Config(width=32, depth=2))
        # An untouched zero projection hides every possible leakage by construction.
        torch.nn.init.normal_(net.readout[-1].weight, std=0.1)
        return net

    def test_records_are_from_training_windows_only(self):
        subject = self.subject
        self.assertFalse(subject.records.features.requires_grad)
        self.assertEqual(subject.records.features[0].abs().sum(), 0)
        for t in (1, 4, 7):
            x = self.text[t - 1 : t, :-1]
            _, a = trace(subject.load(0), x)
            pre, b = trace(subject.load(t - 1), x)
            post = subject.load(t)(x)[0]
            expected = torch.cat(
                [a, b, pre, post, post.new_full((1, self.c.block, 1), self.c.lr)], -1
            )
            torch.testing.assert_close(subject.records.features[t], expected[0])
        self.assertFalse(torch.equal(a, b))
        torch.testing.assert_close(subject.load(0)(x)[0], torch.zeros_like(post))

    def test_strata_and_eval_sweep(self):
        for last in range(2, 19):
            fake = type("Stub", (), {"last": last})()
            for rows in range(3, last + 2):
                steps = stratified(last, rows, torch.Generator())
                self.assertEqual((steps[0], steps[-1]), (0, last))
                seen = []
                for t, row, ids in sweep(fake, rows, 3):
                    self.assertTrue((ids.diff() > 0).all())
                    self.assertEqual(ids[row], t)
                    seen.append(t)
                self.assertEqual(seen, list(range(1, last + 1)))
        g = self.subject.sample(5, 27)
        for x, y in zip(g.inputs("cpu"), self.grid.inputs("cpu")):
            torch.testing.assert_close(x, y)
        self.assertFalse(torch.equal(g.paths, self.subject.sample(5, 28).paths))

    def test_both_copies_masked_and_labels_never_read(self):
        net = self.net()
        g = self.grid
        mask = torch.eye(5, dtype=torch.bool)
        changed = g.paths.clone()
        changed[:, 1:][mask] = (changed[:, 1:][mask] + 1) % self.c.vocab
        a = replace(g, hidden=mask)
        b = replace(a, paths=changed, before=g.before + 10, after=g.after - 10)
        pred = net(*a.inputs("cpu"))
        torch.testing.assert_close(pred, net(*b.inputs("cpu")), rtol=0, atol=0)
        self.assertGreater(pred.abs().sum(), 0)
        self.assertFalse(
            torch.equal(pred, net(*replace(b, hidden=~mask).inputs("cpu")))
        )

    def test_cross_row_gradients_and_step_control(self):
        net = self.net()
        args = list(self.grid.inputs("cpu"))
        args[-1] = args[-1].clone().requires_grad_()
        states = []
        hook = net.blocks[0].register_forward_hook(
            lambda module, inputs, output: states.append(output)
        )
        z = net(*args)
        hook.remove()
        features, intermediate = torch.autograd.grad(z[0, 0, 0], (args[-1], states[0]))
        self.assertGreater(features[-1].abs().sum(), 0)
        self.assertGreater(intermediate[0, -1].abs().sum(), 0)
        self.assertGreater(intermediate[0, 40:50].abs().sum(), 0)  # last query
        self.assertEqual(features[0].abs().sum(), 0)
        a = net(*args, control=True)
        args[-1] = torch.randn_like(args[-1])
        args[-2] = torch.zeros_like(args[-2])
        torch.testing.assert_close(a, net(*args, control=True), rtol=0, atol=0)
        self.assertFalse(torch.equal(z, net(*args)))

    def test_grid_isolation(self):
        net = self.net()
        x = self.grid.inputs("cpu")
        y = self.subject.sample(5, 45).inputs("cpu")
        together = net(*(torch.stack([a, b]) for a, b in zip(x, y)))
        torch.testing.assert_close(
            together, torch.stack([net(*x), net(*y)]), atol=2e-6, rtol=1e-5
        )

    def test_signed_attention_is_additive(self):
        torch.manual_seed(7)
        q, k, v = torch.randn(3, 1, 8, 20, 4)
        result = mixed_attention(q, k, v, 2)
        explicit = q @ k.transpose(-2, -1) / 2
        torch.testing.assert_close(
            result[:, :6], explicit[:, :6].softmax(-1) @ v[:, :6]
        )
        torch.testing.assert_close(result[:, 6:], explicit[:, 6:] @ v[:, 6:] / 16)
        twice = mixed_attention(q, k.repeat(1, 1, 2, 1), v.repeat(1, 1, 2, 1), 2)
        torch.testing.assert_close(twice[:, :6], result[:, :6])
        torch.testing.assert_close(twice[:, 6:], 2 * result[:, 6:])

    def test_teachers_and_disjoint_losses(self):
        g = self.grid
        for i, t in enumerate(g.steps.tolist()):
            x = g.paths[i : i + 1]
            torch.testing.assert_close(
                g.before[i], self.subject.teacher(max(0, t - 1), x)[0]
            )
            torch.testing.assert_close(g.after[i], self.subject.teacher(t, x)[0])
        a = g.after + math.log(self.c.vocab)
        d = g.after - g.before
        self.assertEqual(loss(a, g, "cumulative"), 0)
        self.assertEqual(loss(d, g, "local"), 0)
        self.assertGreater(loss(a, g, "local"), 0)
        self.assertGreater(loss(d, g, "cumulative"), 0)
        for mode in OBJECTIVES:
            pred = torch.zeros_like(a, requires_grad=True)
            value = loss(pred, g, mode)
            if mode == "ce":
                self.assertAlmostEqual(value.item(), math.log(self.c.vocab), places=5)
            value.backward()
            self.assertEqual(pred.grad[~g.hidden].abs().sum(), 0)
            self.assertGreater(pred.grad[g.hidden].abs().sum(), 0)

    def test_end_to_end_local_integration(self):
        # An exact teacher predicting individual updates should recover the
        # endpoint without ever receiving endpoint log rates as an anchor.
        subject = self.subject

        class Oracle:
            def eval(self):
                return self

            def __call__(self, steps, paths, *args, control=False):
                flat = paths.reshape(-1, paths.size(-1))

                def delta(t, x):
                    return (
                        subject.teacher(t, x[None])
                        - subject.teacher(max(0, t - 1), x[None])
                    )[0]

                return torch.stack(
                    [delta(t, x) for t, x in zip(steps.flatten().tolist(), flat)]
                ).reshape(*steps.shape, 5, 9)

        seen = set(map(tuple, self.grid.paths[:, :-1].tolist()))
        prefixes = held_out(subject, seen, 2, 11)
        self.assertFalse(seen.intersection(map(tuple, prefixes.tolist())))
        report, events = evaluate(
            Oracle(), "local", False, subject, prefixes, 5, 42, "cpu", 3, 1e-5
        )
        torch.testing.assert_close(
            events["log_true"], events["log_pred"], rtol=1e-6, atol=1e-5
        )
        self.assertEqual(report["all"]["n"], 18)
        ps = subject.load(7)(prefixes)[0].double().log_softmax(-1)
        torch.testing.assert_close(events["log_true"], log_events(ps, prefixes))

    def test_rare_groups(self):
        t = torch.tensor([-12.0, -11.0, -5.0])
        m = metrics(t, torch.tensor([-11.0, -7.0, -4.0]), t, math.exp(-10))
        self.assertEqual(m["always_rare"]["n"], 1)
        self.assertEqual(m["became_rare"]["n"], 1)
        self.assertEqual(m["all"]["within_two"], 1)

    def test_spans_and_shifted_duplicate_protection(self):
        masks = draw_spans(512, 5, torch.Generator().manual_seed(777))
        self.assertFalse(masks[:, 0, 0].any())
        for span in (~masks[:, 0, 1:], ~masks[:, 1]):
            # No holes in a nonempty visible run.
            self.assertTrue(
                ((span.long().diff(dim=-1) == 1).sum(-1) + span[:, 0].long() <= 1).all()
            )
        hidden = hidden_draws(masks)
        self.assertEqual(set(hidden.sum(-1).tolist()), set(range(1, 6)))
        self.assertTrue((masks[:, 0, 1:] != masks[:, 1, :-1]).any())
        for i in range(4):
            self.assertTrue(
                torch.equal(hidden[:, i], masks[:, 0, i + 1] & masks[:, 1, i])
            )
        self.assertTrue(torch.equal(hidden[:, -1], masks[:, 1, -1]))

    def test_every_checkpoint_and_no_answer_leak(self):
        g = self.subject.sample(5, 26, directional=True)
        # Interior span. Earlier hidden bytes must not enter a later tap.
        spans = g.spans.clone()
        spans[0] = torch.tensor([[0, 1, 0, 0, 1], [1, 1, 1, 0, 1]], dtype=torch.bool)
        g = replace(g, spans=spans, hidden=hidden_draws(spans))
        inputs = g.inputs("cpu", self.subject)
        taps = inputs[-1]
        self.assertEqual(taps.shape, (5, 5, 8, 24))
        self.assertFalse(taps.requires_grad)
        self.assertEqual(taps[spans[:, 0]].abs().sum(), 0)
        for t in range(8):
            _, expected = trace(self.subject.load(t), g.paths[0:1, [0, 2, 3]])
            torch.testing.assert_close(
                taps[0, [0, 2, 3], t], expected[0], rtol=2e-5, atol=2e-6
            )
        x = g.paths.clone()
        x[:, 1:][g.hidden] = (x[:, 1:][g.hidden] + 1) % self.c.vocab
        modified = replace(g, paths=x).inputs("cpu", self.subject)
        torch.testing.assert_close(taps, modified[-1], rtol=0, atol=0)
        net = Estimator(
            self.c, Config(width=32, depth=2, directional=True, query_activations=True)
        )
        torch.nn.init.normal_(net.readout[-1].weight, std=0.1)
        z = net(*inputs)
        torch.testing.assert_close(z, net(*modified), rtol=0, atol=0)
        self.assertGreater(z.abs().sum(), 0)
        other = [*inputs[:-1], torch.randn_like(taps)]
        self.assertFalse(torch.equal(z, net(*other)))
        torch.testing.assert_close(
            net(*inputs, control=True), net(*other, control=True)
        )
        loss(z, g, "ce").backward()
        self.assertGreater(net.tap_read.projection.weight.grad.abs().sum(), 0)
        # Distinct grids may coexist in evaluation batches.
        pair = net(*(torch.stack([a, b]) for a, b in zip(inputs, other)))
        torch.testing.assert_close(
            pair, torch.stack([z, net(*other)]), atol=3e-6, rtol=1e-5
        )

    def test_stream_direction_and_full_cross_attention(self):
        # Both types of head have nonzero weights everywhere permitted.
        q = torch.ones(1, 8, 2, 5, 4)
        v = torch.randn_like(q, requires_grad=True)
        own, cross = stream_attention(q, q, v, 2)
        for side in (0, 1):
            for i in range(5):
                local = torch.autograd.grad(
                    own[:, :, side, i].sum(), v, retain_graph=True
                )[0]
                opposite = torch.autograd.grad(
                    cross[:, :, side, i].sum(), v, retain_graph=True
                )[0]
                expected = torch.arange(5) <= i if side == 0 else torch.arange(5) >= i
                self.assertTrue(
                    torch.equal(local[0, :, side, :, 0] != 0, expected.expand(8, 5))
                )
                self.assertEqual(local[:, :, 1 - side].abs().sum(), 0)
                self.assertTrue((opposite[:, :, 1 - side] != 0).all())
                self.assertEqual(opposite[:, :, side].abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
