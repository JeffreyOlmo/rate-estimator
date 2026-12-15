"""Compare the memory-bounded replay with an ordinary, tiny Qwen3.5 model."""

import importlib.util
from types import SimpleNamespace
import unittest

import torch

from .prepare import run_layers, vocab_argmax


@unittest.skipUnless(
    importlib.util.find_spec("transformers"), "Needs the replay runtime"
)
class ReplayTests(unittest.TestCase):
    @torch.inference_mode()
    def test_decoder(self):
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        torch.manual_seed(122)
        torch.set_num_threads(1)
        cfg = Qwen3_5TextConfig(
            vocab_size=201,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention"],
            tie_word_embeddings=True,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
            },
        )
        cfg._attn_implementation = "sdpa"
        lm = Qwen3_5ForCausalLM(cfg).eval()
        params = {
            "model.language_model." + key: val
            for key, val in lm.model.state_dict().items()
        }
        ids = torch.randint(cfg.vocab_size, (5, 24))
        ids[1:, :22] = ids[:1, :22].clone()
        reference, actual = [], []
        for layer in lm.model.layers:
            layer.register_forward_hook(
                lambda layer, args, y: reference.append(y.clone())
            )
        logits = lm(ids, use_cache=False).logits
        h = run_layers(
            cfg,
            SimpleNamespace(get_tensor=params.__getitem__),
            ids,
            3,
            lambda i, y: actual.append(y.clone()),
            common=22,
        )
        self.assertEqual(len(actual), cfg.num_hidden_layers)
        for r, a in zip(reference, actual, strict=True):
            torch.testing.assert_close(a, r, atol=1e-5, rtol=1e-5)
        weight = lm.model.embed_tokens.weight
        torch.testing.assert_close(h @ weight.T, logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vocab_argmax(h, weight, 33), logits.argmax(-1))
