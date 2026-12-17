"""Tiny CPU tests of the Qwen reader's information and differentiation boundaries."""

from copy import deepcopy
import math
from unittest import TestCase, main

import torch
from torch.nn import functional as F

from experiments.rare_arc.qwen import native

from .estimate import Stream
from .reader import Reader, ReaderConfig, checked, compact, memory, pack_trace
from .subject import Adapter


class ReaderTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(729)
        c = self.cfg = ReaderConfig(
            prefix=8,
            steps=6,
            width=16,
            heads=2,
            depth=2,
            history=3,
            train_rows=2,
            prefix_group=4,
            continuation_group=2,
            residual_scale=2.0,
            change_scale=3.0,
        )
        h = 12
        self.table = torch.randn(96, h)
        self.reader = Reader(self.table, c).eval()
        self.data = dict(
            config=dict(updates=4, repeats=2), cue=[89, 90], choices=[91, 92, 93, 94]
        )
        idx = 0
        for name in ("records", "queries", "validation"):
            rows = self.data[name] = []
            for _ in range(4):
                prefix = torch.randint(25, 89, (2, c.prefix))
                prefix[:, 0] = torch.arange(idx, idx + 2)
                idx += 2
                if name != "records":
                    prefix = prefix.repeat_interleave(2, 0)
                n = len(prefix)
                choices = torch.tensor(self.data["choices"])
                actions = torch.arange(n) % 3 + 1
                ids = torch.cat(
                    [
                        prefix,
                        torch.randint(25, 89, (n, c.steps)),
                        torch.tensor(self.data["cue"]).expand(n, -1),
                        choices[actions, None],
                    ],
                    1,
                )
                if name != "records":
                    rows.append(dict(ids=ids, actions=actions))
                else:
                    base = torch.randn(n, c.steps + 1, h)
                    rows.append(
                        dict(ids=ids, base=base, pre=base + 0.015, post=base - 0.01)
                    )
        checked(self.data, c)
        self.records = [compact(r, self.table, c) for r in self.data["records"]]
        self.x = self.data["queries"][-1]["ids"][:, : c.prefix + c.steps]

    def test_causal_scratchpad_and_action_marginal(self):
        c = self.cfg
        pack = memory(self.records, c)
        prefix = self.x[:, : c.prefix]
        baseline = self.reader(prefix, pack)
        with self.assertRaises(ValueError):
            self.reader(self.x, pack)
        for j in range(c.steps):
            # The state preceding draw j may depend only on earlier draws.
            pos = torch.full((len(self.x),), c.prefix - 1 + j)
            y = self.x.clone()
            y[:, c.prefix + j :] = (y[:, c.prefix + j :] + 1) % len(self.table)
            a, logits = self.reader(self.x, pack, pos)
            other, changed = self.reader(y, pack, pos)
            torch.testing.assert_close(a, baseline)
            torch.testing.assert_close(other, baseline)
            torch.testing.assert_close(changed, logits)
        y = self.x.clone()
        y[:, c.prefix :] = (y[:, c.prefix :] + 1) % len(self.table)
        a, changed = self.reader(y, pack, pos)
        torch.testing.assert_close(a, baseline)
        self.assertFalse(torch.allclose(changed, logits))
        # Check an unmasked prefix really can change the marginal.
        y[:, c.prefix - 1] = 1
        self.assertFalse(torch.allclose(self.reader(y, pack, pos)[0], baseline))

    def test_independent_query_rows(self):
        c = self.cfg
        pack = memory(self.records, c)
        pos = torch.arange(len(self.x)) + c.prefix - 1
        a, z = self.reader(self.x, pack, pos)
        y = self.x.clone()
        y[0] = 4
        b, w = self.reader(y, pack, pos)
        torch.testing.assert_close(a[1:], b[1:])
        torch.testing.assert_close(z[1:], w[1:])
        self.assertFalse(torch.allclose(a[0], b[0]))
        for i in range(len(self.x)):
            b, w = self.reader(self.x[i : i + 1], pack, pos[i : i + 1])
            torch.testing.assert_close(a[i], b[0])
            torch.testing.assert_close(z[i], w[0])

    def test_screen_every_boundary_before_packing(self):
        c = self.cfg
        for name in ("records", "queries", "validation"):
            # Scan every adjacency, including the three cross-field seams.
            for j in range(self.data[name][-1]["ids"].size(1) - 1):
                with self.subTest(name=name, first=j):
                    data = deepcopy(self.data)
                    row = data[name][-1]
                    row["ids"][0, j : j + 2] = torch.tensor(native.PAIR)
                    with self.assertRaisesRegex(ValueError, "forbidden|unsafe|Unsafe"):
                        checked(data, c)
                    if name == "records":
                        # The offending ids exceed the tiny table's size. A
                        # lookup preceding screening would raise IndexError.
                        with self.assertRaises(ValueError):
                            compact(row, self.table, c)

    def test_reject_aliases_repeats_and_wrong_labels(self):
        for mode in [
            "cross",
            "repeat",
            "history",
            "label",
            "cue",
            "missing",
            "negative",
            "unknown",
        ]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                data = deepcopy(self.data)
                valid = data["validation"]
                row = valid[0]
                if mode == "cross":
                    row["ids"][:2, : self.cfg.prefix] = data["queries"][0]["ids"][
                        :2, : self.cfg.prefix
                    ]
                elif mode == "repeat":
                    row["ids"][1, 0] = 55
                elif mode == "history":
                    row["ids"][:2, : self.cfg.prefix] = data["records"][-1]["ids"][
                        0, : self.cfg.prefix
                    ]
                elif mode == "label":
                    row["actions"][0] = 0
                elif mode == "cue":
                    row["ids"][0, -2] = 1
                elif mode == "negative":
                    # A negative index could alias the last legitimate choice.
                    row["actions"][2] = -1
                elif mode == "unknown":
                    data["records"][0]["ids"][0, -1] = 23
                else:
                    valid.pop()
                checked(data, self.cfg)

    def test_stream_exposes_only_history_through_associated_checkpoint(self):
        c = self.cfg
        s = Stream(self.data, self.table, c, seed=1024, batch=2)
        for t in range(s.n):
            batches = [s.batch_at(t + 1 + i * s.n) for i in range(2)]
            expected = memory(self.records[: t + 1], c)
            for ids, actions, pos, pack in batches:
                torch.testing.assert_close(pack, expected)
                self.assertTrue(((0 <= pos) & (pos < c.steps)).all())
                torch.testing.assert_close(
                    ids[:, -1], torch.tensor(self.data["choices"])[actions]
                )
            # Every observed native path contributes once per epoch, including
            # duplicated prompts. This weights each target by its actual count.
            paths = torch.cat([b[0] for b in batches])
            self.assertCountEqual(
                paths.tolist(), self.data["queries"][t]["ids"].tolist()
            )
        past = s.batch_at(1)
        s.records[-1]["trace"].fill_(float("nan"))
        torch.testing.assert_close(s.batch_at(1), past)

    def test_conditional_ce_matches_truncated_prefix_at_each_draw(self):
        c = self.cfg
        stream = Stream(self.data, self.table, c, seed=2, batch=2)
        ids, action, _, pack = stream.batch_at(1)
        prefix_logits = self.reader(ids[:, : c.prefix], pack)
        for j in range(c.steps):
            pos = torch.full_like(action, j)
            batch = (ids, action, pos, pack)
            a, v, logits = stream.losses(self.reader, batch)
            _, short = self.reader(ids[:, : c.prefix + j], pack, c.prefix + pos - 1)
            torch.testing.assert_close(logits, prefix_logits)
            torch.testing.assert_close(a, F.cross_entropy(prefix_logits, action))
            torch.testing.assert_close(v, F.cross_entropy(short, ids[:, c.prefix + j]))
            torch.testing.assert_close(stream.loss(self.reader, batch), (a + v) / 2)

    def test_pooling_boundaries_and_age(self):
        c = self.cfg
        row = self.data["records"][-1]
        last = self.records[-1]
        e = self.table[row["ids"]]
        expected = torch.stack(
            [e[:, i : i + 4].mean(1) * math.sqrt(4) for i in (0, 4)]
            + [e[:, i : i + 2].mean(1) * math.sqrt(2) for i in (8, 10, 12)]
            + [e[:, -1]],
            1,
        )
        torch.testing.assert_close(last["tokens"], expected)
        torch.testing.assert_close(last["base"][:, -1], row["base"][:, -1])
        self.assertEqual(last["tokens"].shape[1], c.slots)
        ages = []
        handle = self.reader.relative.register_forward_pre_hook(
            lambda _, args: ages.append(args[0].clone())
        )
        try:
            for t in range(1, len(self.records) + 1):
                current = self.records[:t][-c.history :]
                token, tap = memory(self.records[:t], c)
                torch.testing.assert_close(
                    token, torch.cat([r["tokens"] for r in current])
                )
                torch.testing.assert_close(
                    tap, torch.cat([r["trace"] for r in current])
                )
                self.reader(self.x[:, : c.prefix], (token, tap))
                expected = torch.arange(len(current) - 1, -1, -1).repeat_interleave(
                    c.train_rows
                )
                torch.testing.assert_close(ages[-1], expected)
            with self.assertRaises(ValueError):
                self.reader(self.x[:, : c.prefix], (token[:-1], tap[:-1]))
        finally:
            handle.remove()

    def test_gradient_only_through_newest_post_update_record(self):
        c = self.cfg
        net = self.reader.requires_grad_(False)
        adapter = Adapter(self.table.shape[1], rank=3)
        torch.nn.init.normal_(adapter.up.weight, std=0.04)
        x = self.x[:, : c.prefix]
        raw = self.data["records"][-1]["base"]
        record = self.records[-1]
        fresh = adapter(record["base"])
        torch.testing.assert_close(fresh, pack_trace(adapter(raw), c))
        tok, old = memory(self.records, c)
        self.assertFalse(net(x, (tok, old)).requires_grad)
        tokens, live = memory(self.records, c, live=fresh)
        torch.testing.assert_close(tok, tokens)
        torch.testing.assert_close(live[: -c.train_rows], old[: -c.train_rows])
        base, residual, step = live[-c.train_rows :].chunk(3, -1)
        torch.testing.assert_close(base, record["base"])
        torch.testing.assert_close(residual, (fresh - base) * c.residual_scale)
        torch.testing.assert_close(step, (fresh - record["pre"]) * c.change_scale)
        loss = F.cross_entropy(net(x, (tokens, live)), torch.arange(len(x)))
        d_tap, d_down, d_up = torch.autograd.grad(
            loss, (fresh, adapter.down.weight, adapter.up.weight)
        )
        self.assertTrue(
            all(
                g.norm().item() > 0 and g.isfinite().all()
                for g in (d_tap, d_down, d_up)
            )
        )
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        # Compare the gradient to direct recomputation at two nearby weights.
        direction = d_up / d_up.norm()
        original = adapter.up.weight.detach().clone()

        @torch.no_grad()
        def probe(delta):
            adapter.up.weight.copy_(original + delta * direction)
            adjusted = pack_trace(adapter(raw), c)
            logits = net(x, memory(self.records, c, live=adjusted))
            return F.cross_entropy(logits, torch.arange(len(x)))

        derivative = (probe(0.003) - probe(-0.003)) / 0.006
        torch.testing.assert_close(derivative, d_up.norm(), rtol=0.02, atol=8e-5)


if __name__ == "__main__":
    main()
