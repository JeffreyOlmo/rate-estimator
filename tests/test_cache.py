import pytest
import torch

from rate_estimator.prompt_cache import QwenPromptCache
from rate_estimator.subject import QwenTraceReader
from rate_estimator.subject import read_logits


def test_mixed_prompt_lengths_and_independent_branches(qwen_config):
    modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    reader = QwenTraceReader(modeling.Qwen3_5ForCausalLM(qwen_config))
    cache = QwenPromptCache.for_reader(reader)
    prompts = [(1, 2, 3), (5, 4, 3, 2, 1), (1, 2, 3)]
    for suffixes in (
        [(6, 7), (8,), (1, 9, 3)],
        [(3,), (2,), (9,)],
        [(6, 7), (8,), (1, 9, 3)],
    ):
        outputs = cache.read(prompts, suffixes, "cpu")
        last_tape, last_logits = cache.read(prompts, suffixes, "cpu", last_only=True)
        for i, (p, s) in enumerate(zip(prompts, suffixes, strict=True)):
            tape, logits = read_logits(reader, torch.tensor([p + s]))
            for got, expected in zip(outputs[i], (tape[0], logits[0]), strict=True):
                torch.testing.assert_close(got, expected, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(last_tape[i], tape[0, -1], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(
                last_logits[i], logits[0, -1], atol=2e-5, rtol=2e-5
            )
    assert len(cache.entries) == 2
