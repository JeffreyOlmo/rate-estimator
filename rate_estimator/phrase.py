"""Historical position-free phrase readout and shared prompt-encoding primitives."""

from contextlib import ExitStack
from functools import partial
from numbers import Integral

import torch

PROTOCOL = "prompt_attention_phrase_local_zero_v2"


def _valid_ids(tokens, vocab):
    return len(tokens) > 0 and all(
        isinstance(t, Integral) and not isinstance(t, bool) and 0 <= t < vocab
        for t in tokens
    )


def _advance(block, state, observed, memory, mask=None):
    # memory holds native-read-enriched estimator states at this same layer.
    here = state + observed
    read = block.history(
        block.norm(here), memory, memory, attn_mask=mask, need_weights=False
    )[0]
    before = here + read
    return block.finish(before + block.predict(before))


def _prompt_content_scores(prompt_length, attn, args, kwargs):
    """Cancel just the cross-boundary RoPE term in the native attention logits."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_rotary_pos_emb,
        repeat_kv,
    )

    h = kwargs["hidden_states"]
    batch, total, _ = h.shape
    q, _ = (
        attn.q_proj(h[:, prompt_length:])
        .reshape(batch, total - prompt_length, -1, 2 * attn.head_dim)
        .chunk(2, -1)
    )
    q = attn.q_norm(q).transpose(1, 2)
    k = attn.k_norm(
        attn.k_proj(h[:, :prompt_length]).reshape(
            batch, prompt_length, -1, attn.head_dim
        )
    ).transpose(1, 2)
    cos, sin = kwargs["position_embeddings"]
    rq, _ = apply_rotary_pos_emb(q, q, cos[:, prompt_length:], sin[:, prompt_length:])
    rk, _ = apply_rotary_pos_emb(k, k, cos[:, :prompt_length], sin[:, :prompt_length])
    raw = q @ repeat_kv(k, attn.num_key_value_groups).transpose(-2, -1)
    rotated = rq @ repeat_kv(rk, attn.num_key_value_groups).transpose(-2, -1)
    # Native SDPA adds this mask before its single softmax over all legal keys.
    mask = torch.full(
        (total, total), float("-inf"), device=h.device, dtype=h.dtype
    ).triu(1)
    bias = mask.expand(batch, q.shape[1], -1, -1).clone()
    bias[:, :, prompt_length:, :prompt_length] = (raw - rotated) * attn.scaling
    return args, dict(kwargs, attention_mask=bias)


def _phrase_native_inputs(reader, prompt, phrase):
    # Unpadded equal-length batch. Causality uses serial time. Three rotary axes
    # use normal prompt positions followed by 0,1,... for the phrase.
    n = prompt.numel()
    ids = torch.cat((prompt.expand(len(phrase), -1), phrase), dim=1)
    time = torch.arange(ids.size(1), device=ids.device)
    local = torch.cat((time[:n], time[: phrase.size(1)]))
    positions = torch.stack((time, local, local, local))[:, None].expand(
        -1, len(phrase), -1
    )
    with ExitStack() as hooks:
        for layer in reader.decoder.layers:
            if layer.block_type == "full_attention":
                hook = layer.self_attn.register_forward_pre_hook(
                    partial(_prompt_content_scores, n), with_kwargs=True
                )
                hooks.callback(hook.remove)
        tape, out = reader._read(ids, position_ids=positions)
    law = (
        reader.lm.get_output_embeddings()(out.last_hidden_state[:, n:])
        .float()
        .softmax(-1)
    )
    return tape[:, n:], law


def _prompt_memory(model, tape, law):
    n = len(law)
    mask = torch.ones(n, n, dtype=torch.bool, device=law.device).triu(1)
    state = (model.subject_distribution(law) + model.input_distribution(law))[None]
    memories = []
    for layer, block in enumerate(model.stages):
        observed = block.observed_read(state, tape[None], layer)
        memory = state + observed
        memories.append(memory)
        state = _advance(block, state, observed, memory, mask)
    return memories


class PositionFreePhrase:
    """Cache the estimator prompt history for independent, prompt-conditioned phrase queries."""

    @torch.inference_mode()
    def __init__(self, model, reader, prompt):
        if model.training or not _valid_ids(prompt, model.config["vocab"]):
            raise ValueError(
                "Provide an evaluation-mode estimator and a nonempty prompt of valid token IDs"
            )
        self.model = model
        self.reader = reader
        self.device = next(model.parameters()).device
        ids = torch.tensor(prompt, device=self.device, dtype=torch.long)
        self.prompt = ids
        tape, law = reader.deployed_inputs(ids)
        n = len(prompt)
        self.prompt_memory = _prompt_memory(model, tape, law)

        self.protocol = PROTOCOL
        self.prompt_rate = None
        if model.config.get("deployed_input") == "prompt_uniform":
            # The uniform CE_without query reads only the fixed prompt and predicts
            # the same greedy event as CE_with. Use its output as the initial law.
            logits = model(tape, law, prompt_lengths=[n])
            self.prompt_rate = logits[-1].float().softmax(-1)
            self.protocol = "prompt_uniform_greedy_prior_phrase_local_zero"

    @torch.inference_mode()
    def scores(self, queries, *, batch_size=32):
        """Final-token vocabulary softmax after reading q; no empirical rates or generated suffix input."""
        if (
            not queries
            or type(batch_size) is not int
            or batch_size < 1
            or any(not _valid_ids(q, self.model.config["vocab"]) for q in queries)
        ):
            raise ValueError(
                "Provide nonempty phrases of valid token IDs and a positive integer batch size"
            )
        groups = {}
        for i, q in enumerate(queries):
            groups.setdefault(len(q), []).append(i)
        result = torch.empty(len(queries), device=self.device, dtype=torch.float64)
        for length, group in groups.items():
            for start in range(0, len(group), batch_size):
                ix = group[start : start + batch_size]
                ids = torch.tensor(
                    [queries[i] for i in ix], device=self.device, dtype=torch.long
                )
                tape, law = _phrase_native_inputs(self.reader, self.prompt, ids)
                if self.prompt_rate is None:
                    input_features = self.model.input_distribution(law)
                else:
                    first = self.model.input_distribution(self.prompt_rate).expand(
                        len(ix), 1, -1
                    )
                    following = torch.nn.functional.embedding(
                        ids[:, 1:], self.model.input_distribution.weight.T
                    )
                    input_features = torch.cat((first, following), dim=1)
                state = self.model.subject_distribution(law) + input_features
                future = torch.ones(
                    length, length, dtype=torch.bool, device=self.device
                ).triu(1)
                for layer, block in enumerate(self.model.stages):
                    fixed = self.prompt_memory[layer]
                    obs = block.observed_read(state, tape, layer)
                    memory = torch.cat(
                        (fixed.expand(len(ix), -1, -1), state + obs), dim=1
                    )
                    mask = torch.nn.functional.pad(
                        future, (fixed.size(1), 0), value=False
                    )
                    state = _advance(block, state, obs, memory, mask)
                logits = self.model.rate_head(self.model.output_norm(state[:, -1]))
                result[ix] = (
                    logits.double()
                    .log_softmax(-1)
                    .gather(1, ids[:, -1:])
                    .squeeze(1)
                    .exp()
                )
        return result
