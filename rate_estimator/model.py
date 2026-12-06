"""Causal, depth-aligned attention over groups of observed histories."""

import torch
from torch import nn
from torch.nn import functional as F


class SerialLayer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.native_norm = nn.LayerNorm(width)
        self.native = nn.MultiheadAttention(width, heads, batch_first=True)
        self.peer_norm = nn.LayerNorm(width)
        self.peer = nn.MultiheadAttention(width, heads, batch_first=True)
        self.predict_post = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )


def time_attention(attention, queries, memory, positions_per_chunk=64):
    """Time-major attention over all keys at or before a query's observed position.

    Inputs are [batch, time, streams, width]; memory streams may include native
    layers or a (history, estimator layer) pair. Project memory once per layer.
    """
    batch, time, queries_per_time, width = queries.shape
    if memory.shape[:2] != (batch, time) or memory.shape[-1] != width:
        raise ValueError("Memory and query time axes must agree")
    keys_per_time, heads = memory.size(2), attention.num_heads

    def project(x, weight, bias):
        x = F.linear(x.flatten(1, 2), weight, bias)
        return x.reshape(batch, -1, heads, width // heads).transpose(1, 2)

    wq, wk, wv = attention.in_proj_weight.chunk(3)
    bq, bk, bv = attention.in_proj_bias.chunk(3)
    q = project(queries, wq, bq)
    k, v = project(memory, wk, bk), project(memory, wv, bv)
    result = []
    position = torch.arange(time, device=q.device)
    for start in range(0, time, positions_per_chunk):
        end = min(time, start + positions_per_chunk)
        qpos = position[start:end].repeat_interleave(queries_per_time)
        kpos = position[:end].repeat_interleave(keys_per_time)
        result.append(
            F.scaled_dot_product_attention(
                q[:, :, start * queries_per_time : end * queries_per_time],
                k[:, :, : end * keys_per_time],
                v[:, :, : end * keys_per_time],
                attn_mask=qpos[:, None] >= kpos[None, :],
            )
        )
    joined = torch.cat(result, 2).transpose(1, 2).reshape_as(queries)
    return attention.out_proj(joined)


class RateEstimator(nn.Module):
    """Read both native traces up to the current cut and predict the next winner."""

    architecture = "rate-estimator-serial-communicating-histories-v1"
    legacy_architectures = ("prism-serial-communicating-histories-v1",)

    def __init__(
        self,
        source_width,
        subject_width,
        source_depth,
        subject_depth,
        output_vocab,
        *,
        width=64,
        heads=4,
    ):
        super().__init__()
        self.config = dict(
            width=width,
            heads=heads,
            horizon=1,
            source_width=source_width,
            source_depth=source_depth,
            subject_depth=subject_depth,
            subject_width=subject_width,
            output_vocab=output_vocab,
        )
        if min(source_depth, subject_depth) < 1:
            raise ValueError("Both interpreters must have at least one native cut")
        self.seed = nn.Parameter(torch.zeros(width))
        self.native_project = nn.ModuleList(
            [
                nn.Linear(size, width)
                for size in [source_width] * source_depth
                + [subject_width] * subject_depth
            ]
        )
        self.layers = nn.ModuleList(
            SerialLayer(width, heads) for _ in self.native_project
        )
        self.output_norm = nn.LayerNorm(width)
        self.rate_head = nn.Linear(width, self.config["output_vocab"])
        nn.init.normal_(self.rate_head.weight, std=0.01)
        nn.init.zeros_(self.rate_head.bias)

    @classmethod
    def from_checkpoint(cls, snapshot, device="cpu"):
        if (
            snapshot["architecture"]
            not in (cls.architecture, *getattr(cls, "legacy_architectures", ()))
            or snapshot["config"]["horizon"] != 1
        ):
            raise ValueError("Expected a serial one-token estimator checkpoint")
        cfg = dict(snapshot["config"])
        cfg.pop("horizon")
        # The first pilot recorded the subject width only in the native projection.
        cfg.setdefault(
            "subject_width",
            snapshot["model"][f"native_project.{cfg['source_depth']}.weight"].shape[1],
        )
        model = cls(**cfg).to(device)
        model.load_state_dict(snapshot["model"])
        return model.eval()

    def readout(self, state):
        return {"logits": self.rate_head(self.output_norm(state))}

    def encode(self, source, subject, *, return_layers=False):
        """Native tapes both end at the last revealed token, never the token being integrated out."""
        if (
            source.ndim != 5
            or subject.ndim != 5
            or source.shape[:3] != subject.shape[:3]
        ):
            raise ValueError(
                "Expected aligned [group, history, time, cut, feature] tapes"
            )
        if (
            source.size(3) != self.config["source_depth"]
            or subject.size(3) != self.config["subject_depth"]
        ):
            raise ValueError("Incompatible native tape depths")
        batch, histories, time = source.shape[:3]
        width = self.config["width"]
        state = self.seed.expand(batch, histories, time, width)
        keys, earlier, losses = [], [], []
        for depth, layer in enumerate(self.layers):
            if depth < source.size(3):
                raw = source[..., depth, :]
            else:
                raw = subject[..., depth - source.size(3), :]
            keys.append(self.native_project[depth](raw).flatten(0, 1))
            native = time_attention(
                layer.native,
                layer.native_norm(state).reshape(-1, time, 1, width),
                torch.stack(keys, dim=2),
            )
            state = state + native.reshape_as(state)
            # All current-layer messages read the same pre-message state. Earlier
            # layers have already completed their own causal message updates.
            current = state.transpose(1, 2)
            peer_keys = layer.peer_norm(torch.cat([*earlier, current], 2))
            message = time_attention(
                layer.peer, layer.peer_norm(current), peer_keys
            ).transpose(1, 2)
            losses.append(
                (layer.predict_post(state) - (state + message).detach())
                .square()
                .mean((1, 2, 3))
            )
            state = state + message
            state = state + layer.ff(state)
            earlier.append(state.transpose(1, 2))
        if return_layers:
            return [layer.transpose(1, 2) for layer in earlier]
        return state, torch.stack(losses).mean(0)

    def forward(self, source, subject):
        state, message_loss = self.encode(source, subject)
        return self.readout(state)["logits"], message_loss

    def law_logits(self, source, subject):
        """Single-history inference uses exactly the communicating receiver trained in a group."""
        logits, _ = self(source[:, None], subject[:, None])
        return logits[:, 0]
