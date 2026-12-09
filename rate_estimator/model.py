"""Shared vocabulary head with prompt-conditioned and branch-assisted attention."""

import torch
from torch import nn


class BranchStage(nn.Module):
    def __init__(
        self, native_width, width, heads, branch_attention_prior, read_depth=None
    ):
        super().__init__()
        self.branch_attention_prior = branch_attention_prior
        self.native = nn.Linear(native_width, width)
        self.norm = nn.LayerNorm(width)
        self.history = nn.MultiheadAttention(width, heads, batch_first=True)
        self.branch = nn.MultiheadAttention(
            width, heads, kdim=native_width, vdim=native_width, batch_first=True
        )
        self.predict = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        )
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 4),
            nn.GELU(),
            nn.Linear(width * 4, width),
        )

        self.read_depth = read_depth
        if read_depth is not None:
            self.prefix_layer_bias = nn.Parameter(torch.zeros(heads, read_depth))
            self.branch_layer_bias = nn.Parameter(torch.zeros(heads, read_depth))

    def observed_read(self, state, actual, layer):
        if self.read_depth is None:
            return self.native(actual.select(-2, layer))
        if actual.size(-2) != self.read_depth:
            raise ValueError("Native depth differs from the configured layer read")
        # Each position queries only its own frozen subject tape, once per head.
        heads = self.history.num_heads
        values = self.native(actual).unflatten(-1, (heads, -1))
        keys = nn.functional.layer_norm(values, (values.size(-1),))
        query = self.norm(state).unflatten(-1, (heads, -1)).unsqueeze(-3)
        scores = (query * keys).sum(-1) / keys.size(-1) ** 0.5
        weights = (scores + self.prefix_layer_bias.T).softmax(-2).to(values.dtype)
        return (weights.unsqueeze(-1) * values).sum(-3).flatten(-2)

    def branch_memory(self, activations, mass, layer, dtype):
        if self.read_depth is None:
            bias = None
            if self.branch_attention_prior == "law_mass":
                bias = mass.log().to(dtype).unsqueeze(-2)
                bias = bias.repeat_interleave(self.branch.num_heads, dim=-2)
                bias = bias.reshape(-1, 1, mass.size(-1))
            return activations.select(-2, layer), bias
        if activations.size(-2) != self.read_depth:
            raise ValueError("Branch depth differs from the configured layer read")
        # Joint attention over (sampled child, native layer). Every child has
        # the same set of layers, so its base mass enters the scores just once.
        tokens = activations.flatten(-3, -2)
        bias = self.branch_layer_bias.unsqueeze(1).expand(
            *mass.shape[:-1], -1, mass.size(-1), -1
        )
        if self.branch_attention_prior == "law_mass":
            bias = bias + mass.log().to(bias.dtype).unsqueeze(-2).unsqueeze(-1)
        return tokens, bias.to(dtype).reshape(-1, 1, tokens.size(-2))

    def history_read(self, state, observed, future):
        memory = state + observed
        context, _ = self.history(
            self.norm(memory), memory, memory, attn_mask=future, need_weights=False
        )
        return context

    def free_context(self, state, observed, future):
        return observed + self.history_read(state, observed, future)

    def branch_message(self, before, rows, layer):
        from .teacher import BranchRuns, DenseBranchStates

        if isinstance(rows, BranchRuns):
            offset = rows.first_cut
            messages = [torch.zeros_like(before[:offset])]
            for run in rows.runs:
                section = before[offset : offset + len(run)]
                if run.mass.size(-1):
                    messages.append(self.branch_message(section, run, layer))
                else:
                    messages.append(torch.zeros_like(section))
                offset += len(run)
            return torch.cat(messages)
        if isinstance(rows, DenseBranchStates):
            tape, bias = self.branch_memory(
                rows.activations, rows.mass, layer, before.dtype
            )
            message, _ = self.branch(
                self.norm(before[rows.first_cut :])[:, None],
                tape,
                tape,
                attn_mask=bias,
                need_weights=False,
            )
            return torch.cat(
                (torch.zeros_like(before[: rows.first_cut]), message[:, 0])
            )
        messages = []
        for i, row in enumerate(rows):
            if not len(row.mass):
                messages.append(torch.zeros_like(before[i : i + 1]))
                continue
            tape, bias = self.branch_memory(
                row.activations, row.mass, layer, before.dtype
            )
            message, _ = self.branch(
                self.norm(before[i : i + 1]),
                tape,
                tape,
                attn_mask=bias,
                need_weights=False,
            )
            messages.append(message)
        return torch.cat(messages)

    def finish(self, x):
        return x + self.ff(x)


class RateEstimator(nn.Module):
    def __init__(
        self,
        vocab,
        native_width,
        stages,
        width,
        heads,
        read_depth,
        branch_attention_prior="law_mass",
        deployed_input="prefix",
    ):
        super().__init__()
        if deployed_input not in ("prefix", "prompt_prefix_softmax", "prompt_uniform"):
            raise ValueError(f"Unknown deployed input: {deployed_input}")
        if branch_attention_prior not in ("law_mass", "uniform"):
            raise ValueError(
                f"Unknown branch attention prior: {branch_attention_prior}"
            )
        self.config = dict(
            vocab=vocab,
            native_width=native_width,
            stages=stages,
            width=width,
            heads=heads,
            branch_attention_prior=branch_attention_prior,
            all_future=False,
            cross_history=False,
        )
        self.native_depth = stages if read_depth is None else read_depth
        self.config.update(
            read_depth=read_depth, deployed_input=deployed_input,
            format_version=1 if deployed_input == "prefix" else 2,
        )
        frequencies = 10000.0 ** (-torch.arange(0, width, 2).float() / width)
        self.register_buffer("position_frequencies", frequencies, persistent=False)
        self.subject_distribution = nn.Linear(vocab, width, bias=False)
        self.input_distribution = nn.Linear(vocab, width, bias=False)
        self.stages = nn.ModuleList(
            BranchStage(native_width, width, heads, branch_attention_prior, read_depth)
            for _ in range(stages)
        )
        self.output_norm = nn.LayerNorm(width)
        self.rate_head = nn.Linear(width, vocab)

    def position_deployed_input(self, features, positions):
        """Encode the zero-based cut within its own trace, before the first layer."""
        if self.config["format_version"] == 1:
            return features
        angles = positions.unsqueeze(-1) * self.position_frequencies
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        return features + encoding[..., : features.size(-1)].to(features.dtype)

    def restore_format(self, config):
        version = config.get("format_version", 1)
        if version not in (1, 2):
            raise ValueError(f"Unsupported rate estimator checkpoint version {version}")
        self.config["format_version"] = version

    def forward(
        self, actual, softmax, branches=None, *, prompt_lengths, segment_lengths=None
    ):
        """Packed traces have independent causal histories. A cut includes its current token."""
        cuts = len(softmax)
        lengths = segment_lengths or [cuts]
        if (
            sum(lengths) != cuts
            or len(lengths) != len(prompt_lengths)
            or any(not 1 <= p <= n for p, n in zip(prompt_lengths, lengths))
        ):
            raise ValueError("Supply a nonempty fixed prompt in every packed segment")
        if actual.shape[:2] != (cuts, self.native_depth) or (
            branches is not None and len(branches) != cuts
        ):
            raise ValueError(
                "Expected aligned subject activations and branches for each cut"
            )
        law = self.input_distribution(softmax.float())
        state = self.subject_distribution(softmax.float()) + law
        teacher = state
        future = torch.ones((cuts, cuts), device=state.device, dtype=torch.bool).triu(1)
        if len(lengths) > 1:
            lens = torch.as_tensor(lengths, device=state.device)
            segment = torch.arange(len(lens), device=state.device).repeat_interleave(
                lens, output_size=cuts
            )
            future |= segment[:, None] != segment[None, :]
        prompt_only = self.config["deployed_input"] != "prefix"
        if prompt_only:
            indices, offset = [], 0
            for n, length in zip(prompt_lengths, lengths, strict=True):
                indices.extend(range(offset, offset + n))
                offset += length
            prompt_idx = torch.tensor(indices, device=state.device)
            prompt_mask = future.index_select(1, prompt_idx)
            deployed = (
                self.input_distribution.weight.mean(dim=1).expand_as(law)
                if self.config["deployed_input"] == "prompt_uniform"
                else law
            )
            positions = torch.cat([torch.arange(n, device=state.device) for n in lengths])
            deployed = self.position_deployed_input(deployed, positions)
            if branches is None:
                state = state.index_select(0, prompt_idx)
                actual = actual.index_select(0, prompt_idx)
                future = prompt_mask.index_select(0, prompt_idx)
        for layer, block in enumerate(self.stages):
            observed = block.observed_read(state, actual, layer)
            if prompt_only:
                memory = state + observed
                if branches is not None:
                    memory = memory.index_select(0, prompt_idx)
                read = block.history(
                    block.norm(deployed), memory, memory, attn_mask=prompt_mask,
                    need_weights=False,
                )[0]
                before = deployed + read
                deployed = block.finish(before + block.predict(before))
            # Both heads read the same causal estimator history. A hypothetical
            # child enters only the assisted state at its own cut.
            context = block.free_context(state, observed, future)
            before = state + context
            state = block.finish(before + block.predict(before))
            if branches is not None:
                before = teacher + context
                teacher = block.finish(
                    before + block.branch_message(before, branches, layer)
                )
        logits = self.rate_head(self.output_norm(deployed if prompt_only else state))
        if branches is None:
            return logits
        return logits, self.rate_head(self.output_norm(teacher))

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cpu"):
        cfg = checkpoint["config"]
        if (
            cfg.get("deployed_input", "prefix")
            not in ("prefix", "prompt_prefix_softmax", "prompt_uniform")
            or cfg.get("softmax_mean_head")
            or cfg.get("all_future")
            or cfg.get("cross_history")
            or checkpoint.get("objective") is not None
            or checkpoint.get("sequence_head") is not None
        ):
            raise ValueError(
                "Expected a one-step vocabulary-head pretraining checkpoint"
            )
        mode = cfg.get("deployed_input", "prefix")
        model = cls(
            **{
                k: cfg[k] for k in ("vocab", "native_width", "stages", "width", "heads")
            },
            read_depth=cfg.get("read_depth"),
            branch_attention_prior=cfg.get("branch_attention_prior", "law_mass"),
            deployed_input=mode,
        )
        model.restore_format(cfg)
        model.load_state_dict(checkpoint["weights"])
        return model.to(device).eval()
