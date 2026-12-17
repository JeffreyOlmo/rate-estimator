"""Cheap cache, causal alignment and gradient checks without pretrained weights."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch
from torch import nn

from .subject import Subject


class _SumCache:
    def __init__(self, state):
        self.state = state

    def reorder_cache(self, index):
        self.state = self.state.index_select(0, index)


class _SumLM(nn.Module):
    def __init__(self, vocab=31):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, 8)
        self.calls = []

    def forward(self, input_ids, *, past_key_values=None, use_cache=False):
        self.calls.append(tuple(input_ids.shape))
        x = self.embed_tokens(input_ids).cumsum(1)
        if past_key_values is not None:
            x = x + past_key_values.state
        return SimpleNamespace(
            last_hidden_state=x / 8,
            past_key_values=_SumCache(x[:, -1:]) if use_cache else None,
        )


class SubjectTest(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(923)
        self.rng = torch.Generator().manual_seed(162)
        self.prefix = torch.randint(31, (3, 48))
        self.subj = Subject(_SumLM(), rank=3)

    def _check(self, model, steps, cue, choices):
        prefix = self.prefix
        t = prefix.size(1)
        batch = model.generate(prefix, steps, self.rng, cue, choices, repeats=2)
        n = len(prefix) * 2
        torch.testing.assert_close(batch.ids[:, :t], prefix.repeat_interleave(2, 0))
        torch.testing.assert_close(batch.reasoning, batch.ids[:, t : t + steps])
        teacher = model.base(batch.ids[:, :-1])
        positions = list(range(t - 1, t - 1 + steps))
        if choices is not None:
            positions.append(teacher.shape[1] - 1)
            torch.testing.assert_close(batch.ids[:, -1], batch.choices[batch.actions])
            torch.testing.assert_close(
                batch.ids[:, t + steps : -1], batch.cue.expand(n, -1)
            )
        torch.testing.assert_close(
            teacher[:, positions], batch.hidden, rtol=1e-4, atol=1e-5
        )
        self.assertFalse(batch.hidden.requires_grad)
        terms = []
        if steps:
            lp = model.logits(teacher[:, positions[:steps]]).log_softmax(-1)
            terms.append(lp.gather(-1, batch.reasoning[..., None]).squeeze(-1))
        if choices is not None:
            logits = model.logits(teacher[:, -1], batch.choices)
            torch.testing.assert_close(logits, batch.answer_logits)
            terms.append(logits.log_softmax(-1).gather(1, batch.actions[:, None]))
        target = torch.cat(terms, 1)
        params = tuple(model.adapter.parameters())
        expected = torch.autograd.grad(target.sum(), params)
        with patch.object(model.lm, "forward", side_effect=AssertionError):
            for chunk in (5, 128):
                scores = model.replay(batch, chunk)
                torch.testing.assert_close(scores, target, atol=1e-5, rtol=1e-4)
                grads = torch.autograd.grad(scores.sum(), params)
                torch.testing.assert_close(grads, expected, atol=2e-5, rtol=1e-4)
                self.assertGreater(grads[1].norm().item(), 0.0)

    def test_initialization_forks_and_replay(self):
        h = self.subj.base(self.prefix)
        torch.testing.assert_close(self.subj.adapt(h), h, atol=0, rtol=0)
        self.assertFalse(any(p.requires_grad for p in self.subj.lm.parameters()))
        self.subj.lm.calls.clear()
        with torch.no_grad():
            self.subj.adapter.up.weight.normal_(std=0.05)
        self._check(self.subj, 4, [3, 7], [0, 1, 2, 3])
        self.assertEqual(
            self.subj.lm.calls, [(3, 48), (6, 1), (6, 1), (6, 1), (6, 3), (6, 54)]
        )
        self._check(self.subj, 0, [], [0, 1, 2, 3])
        self._check(self.subj, 0, [8], [0, 1, 2, 3])
        self._check(self.subj, 4, None, None)

    def test_joint_screen(self):
        model = Subject(_SumLM(vocab=22000), rank=3)
        a, b = 21826, 1636
        for prefix, tokens, cue, options in [
            ([1, a], [b], [], [0, 1]),
            ([1, 2], [a, b], [], [0, 1]),
            ([1, 2], [a], [b], [0, 1]),
            ([1, 2], [1], [a], [b, 1]),
            ([1, a], [], [], [b, 1]),
        ]:
            draws = [torch.tensor([i]) for i in [*tokens, 0]]
            with patch.object(model, "_draw", side_effect=draws), self.assertRaises(
                ValueError
            ):
                model.generate(
                    torch.tensor([prefix]), len(tokens), self.rng, cue, options
                )
        with self.assertRaises(ValueError):
            model.base(torch.tensor([[a, b]]))

    def test_draw_distribution(self):
        p = torch.tensor([0.05, 0.20, 0.75])
        samples = self.subj._draw(p.log().expand(50000, -1), self.rng)
        torch.testing.assert_close(
            samples.bincount() / len(samples), p, atol=0.01, rtol=0
        )

    def test_tiny_mixed_qwen_cache(self):
        if not find_spec("transformers") or not find_spec(
            "transformers.models.qwen3_5"
        ):
            self.skipTest("Run with the pinned Qwen3.5 Transformers runtime")
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

        cfg = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention"],
            max_position_embeddings=1024,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 3, 3],
            },
        )
        cfg._attn_implementation = "sdpa"
        self._check(Subject(Qwen3_5TextModel(cfg), rank=4), 4, [6, 2, 4], [1, 2, 3, 4])


if __name__ == "__main__":
    main()
