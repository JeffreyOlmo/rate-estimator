"""Frozen Qwen3.5 subject. Read the post-mixer and post-MLP residuals of each layer."""

import torch


class QwenTraceReader:
    def __init__(self, subject, read_stages=None):
        self.lm = subject.eval().requires_grad_(False)
        self.decoder = subject.model
        self.vocab, self.hidden = self.lm.get_output_embeddings().weight.shape
        native_depth = 2 * len(self.decoder.layers)
        self.read_stages = (
            tuple(range(native_depth)) if read_stages is None else tuple(read_stages)
        )
        if not self.read_stages or any(
            i < 0 or i >= native_depth for i in self.read_stages
        ):
            raise ValueError("Requested a missing native activation stage")
        self.depth = len(self.read_stages)

    @torch.no_grad()
    def _read(self, ids, *, cache=None, use_cache=False, **inputs):
        residuals = []
        handles = []
        # The input to the second norm is the unnormalized post-mixer residual.
        for block in self.decoder.layers:
            handles.append(
                block.post_attention_layernorm.register_forward_pre_hook(
                    lambda module, args: residuals.append(args[0])
                )
            )
            handles.append(
                block.register_forward_hook(
                    lambda module, args, output: residuals.append(output)
                )
            )
        try:
            out = self.decoder(
                input_ids=ids, past_key_values=cache, use_cache=use_cache, **inputs
            )
        finally:
            for handle in handles:
                handle.remove()
        return torch.stack([residuals[i] for i in self.read_stages], dim=-2), out

    @torch.no_grad()
    def deployed_inputs(self, ids):
        states, out = self._read(ids[None])
        p = (
            self.lm.get_output_embeddings()(out.last_hidden_state[0])
            .float()
            .softmax(-1)
        )
        return states[0], p


def configure_replay_kernels(reader, *, fused):
    """Use FP32 for every operation. Scope the kernel selection to this frozen replay subject."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen

    config = getattr(getattr(reader, "decoder", None), "config", None)
    if getattr(config, "model_type", None) != "qwen3_5_text":
        raise ValueError(
            "The FP32 recurrent replay backend requires a Qwen3.5 text decoder"
        )
    if fused:
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        from kernels import get_kernel

        conv = get_kernel("kernels-community/causal-conv1d", version=1)
    for layer in reader.decoder.layers:
        mixer = getattr(layer, "linear_attn", None)
        if mixer is None:
            continue
        norm_weight = mixer.norm.weight
        if norm_weight.dtype != torch.float32:
            raise ValueError("FP32 recurrent replay requires a float32 subject")
        norm = qwen.Qwen3_5RMSNormGated(mixer.head_v_dim, eps=mixer.layer_norm_epsilon)
        norm.weight = norm_weight
        mixer.norm = norm.eval()
        mixer.causal_conv1d_fn = conv.causal_conv1d_fn if fused else None
        mixer.causal_conv1d_update = (
            conv.causal_conv1d_update if fused else qwen.torch_causal_conv1d_update
        )
        mixer.chunk_gated_delta_rule = (
            fused_recurrent_gated_delta_rule
            if fused
            else qwen.torch_chunk_gated_delta_rule
        )
        mixer.recurrent_gated_delta_rule = (
            fused_recurrent_gated_delta_rule
            if fused
            else qwen.torch_recurrent_gated_delta_rule
        )


def load_reader(spec, device):
    from transformers import Qwen3_5ForCausalLM

    lm = Qwen3_5ForCausalLM.from_pretrained(
        spec["model"], revision=spec.get("revision"), dtype=torch.float32
    )
    return QwenTraceReader(lm.to(device))


def read_logits(reader, ids, last=None):
    tape, output = reader._read(ids)
    hidden = output.last_hidden_state
    if last is not None:
        hidden = hidden[torch.arange(len(ids), device=ids.device), last]
    return tape, reader.lm.get_output_embeddings()(hidden)
