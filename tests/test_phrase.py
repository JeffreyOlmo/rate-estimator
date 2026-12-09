from types import SimpleNamespace

import pytest
import torch

from rate_estimator.model import RateEstimator
from rate_estimator.phrase import PositionFreePhrase
from rate_estimator.subject import QwenTraceReader


class Reader(QwenTraceReader):
    """Causal stand-in that records every native input and position."""

    def __init__(self):
        self.calls = []
        self.decoder = SimpleNamespace(layers=[])
        proj = torch.nn.Linear(8, 11)
        self.lm = SimpleNamespace(get_output_embeddings=lambda: proj)

    def _read(self, ids, *, position_ids=None):
        self.calls.append(
            (ids.tolist(), None if position_ids is None else position_ids.tolist())
        )
        pos = (
            position_ids
            if position_ids is not None
            else torch.arange(ids.shape[1])[None]
        )
        if pos.ndim == 3:
            pos = pos[1]
        x = torch.nn.functional.one_hot((ids.cumsum(1) + pos) % 8, 8).float()
        return x.unsqueeze(-2), SimpleNamespace(last_hidden_state=x)


def setup():
    torch.manual_seed(19)
    model = RateEstimator(11, 8, 2, width=8, heads=2, read_depth=1)
    return model.eval(), Reader()


@torch.inference_mode()
def dense_score(model, reader, prompt, query):
    # Independent dense pass through all real tokens. No extra state before q[0].
    n, m = len(prompt), len(query)
    serial = torch.arange(n + m)
    local = torch.cat([serial[:n], serial[:m]])
    tape, out = reader._read(
        torch.tensor([prompt + query]),
        position_ids=torch.stack([serial, local, local, local])[:, None],
    )
    p = reader.lm.get_output_embeddings()(out.last_hidden_state).softmax(-1)
    state = model.subject_distribution(p) + model.input_distribution(p)
    mask = torch.ones(n + m, n + m, dtype=torch.bool).triu(1)
    for i, block in enumerate(model.stages):
        obs = block.observed_read(state, tape, i)
        before = state + block.free_context(state, obs, mask)
        state = block.finish(before + block.predict(before))
    return (
        model.rate_head(model.output_norm(state[0, -1])).double().softmax(-1)[query[-1]]
    )


def test_query_frames_and_last_token_readout_match_dense_causal_reference():
    model, reader = setup()
    prompt, queries = [9, 2, 4], [[1, 3], [7], [1, 3, 7], [4, 0]]
    probe = PositionFreePhrase(model, reader, prompt)
    scores = probe.scores(queries)
    assert reader.calls[0] == ([prompt], None)
    for (ids, positions), suffixes in zip(
        reader.calls[1:],
        ([queries[0], queries[3]], [queries[1]], [queries[2]]),
        strict=True,
    ):
        assert ids == [prompt + q for q in suffixes]
        serial = list(range(len(ids[0])))
        local = list(range(len(prompt))) + list(range(len(suffixes[0])))
        assert positions == [[serial] * len(ids), *[[local] * len(ids)] * 3]
    expected = torch.stack([dense_score(model, reader, prompt, q) for q in queries])
    torch.testing.assert_close(scores, expected, atol=1e-7, rtol=1e-6)
    for invalid in ([[]], [[-1]], [[11]]):
        with pytest.raises(ValueError):
            probe.scores(invalid)


@torch.inference_mode()
def test_qwen_content_only_prompt_edges_and_causality():
    mod = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers import Qwen3_5TextConfig
    from rate_estimator.phrase import (
        _phrase_native_inputs,
        _prompt_content_scores,
    )

    torch.manual_seed(5)
    config = Qwen3_5TextConfig(
        vocab_size=31,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [1, 1, 0],
        },
    )
    reader = QwenTraceReader(mod.Qwen3_5ForCausalLM(config))
    attn = reader.decoder.layers[-1].self_attn
    h = torch.randn(1, 5, 32)
    n = 2
    cos, sin = reader.decoder.rotary_emb(h, torch.tensor([[0, 1, 0, 1, 2]]))
    args = dict(hidden_states=h, position_embeddings=(cos, sin), attention_mask=None)
    _, adjusted = _prompt_content_scores(n, attn, (), args)
    # Independent direct construction of the intended attention logits.
    q = attn.q_proj(h).view(1, 5, 2, 32).chunk(2, -1)[0]
    q = attn.q_norm(q).transpose(1, 2)
    k = (
        attn.k_norm(attn.k_proj(h).reshape(1, 5, 1, 16))
        .transpose(1, 2)
        .expand(-1, 2, -1, -1)
    )
    rq, rk = mod.apply_rotary_pos_emb(q, k, cos, sin)
    native = (rq @ rk.transpose(-1, -2)) * attn.scaling
    expected = native.clone()
    expected[:, :, n:, :n] = (
        q[:, :, n:] @ k[:, :, :n].transpose(-1, -2)
    ) * attn.scaling
    expected.masked_fill_(torch.ones(5, 5, dtype=torch.bool).triu(1), -torch.inf)
    torch.testing.assert_close(native + adjusted["attention_mask"], expected)
    # The first phrase read depends on the prompt, and is invariant to later phrase tokens.
    qids = torch.tensor([[6, 7, 8], [6, 2, 4]])
    t, p = _phrase_native_inputs(reader, torch.tensor([3, 4, 5]), qids)
    torch.testing.assert_close(t[0, 0], t[1, 0])
    torch.testing.assert_close(p[0, 0], p[1, 0])
    t2, _ = _phrase_native_inputs(reader, torch.tensor([1, 1, 2]), qids)
    assert not torch.allclose(t[0, 0], t2[0, 0])


def test_first_phrase_input_uses_uniform_prompt_readout():
    _, reader = setup()
    model = RateEstimator(
        11, 8, 2, width=8, heads=2, read_depth=1, deployed_input="prompt_uniform"
    ).eval()
    probe = PositionFreePhrase(model, reader, [3, 7, 2])
    tape, law = reader.deployed_inputs(torch.tensor([3, 7, 2]))
    expected = model(tape, law, prompt_lengths=[3])[-1].softmax(-1)
    torch.testing.assert_close(expected, probe.prompt_rate)
    inputs = []
    handle = model.input_distribution.register_forward_pre_hook(
        lambda m, args: inputs.append(args[0].detach().clone())
    )
    try:
        score = probe.scores([[2, 7, 1]])
    finally:
        handle.remove()
    assert score.isfinite().all()
    torch.testing.assert_close(inputs[0], expected)
    assert probe.protocol == "prompt_uniform_greedy_prior_phrase_local_zero"
