"""Differentiable prompt-only rollout and terminal contiguous-occurrence readout."""

import torch
from torch import nn

import torch.nn.functional as F
from .model import RateEstimator


class SequenceOccurrenceHead(nn.Module):
    """Read the observed prefix state and the query's token representations in order."""

    def __init__(self, width):
        super().__init__()
        self.token_norm = nn.LayerNorm(width)
        self.encoder = nn.GRUCell(width, width)
        self.correction = nn.Linear(width, 1)
        nn.init.zeros_(self.correction.bias)
        nn.init.normal_(self.correction.weight, std=0.005)

    def forward(self, states, rate_head, queries):
        # Each state is a real prompt + observed response prefix. The query never
        # enters the subject's causal history. -1 pads queries only on the right.
        ids = queries.clamp_min(0)
        vectors = F.embedding(ids, rate_head.weight)
        biases = rate_head.bias[ids]
        singleton = torch.einsum(
            "...cd,...qnd->...cqn", states, vectors
        ) + biases.unsqueeze(-3)
        valid = queries >= 0
        lengths = valid.sum(-1)
        # Start longer queries with a length discount on the constituent occurrence
        # probabilities. The recurrent correction is fitted to exact match labels.
        prior = (F.logsigmoid(singleton) * valid.unsqueeze(-3)).sum(-1) - 2.5 * (
            lengths.unsqueeze(-2) - 1
        )
        prior = torch.where(lengths.unsqueeze(-2) == 1, singleton[..., 0], prior)
        hidden = states.unsqueeze(-2).expand(*states.shape[:-1], queries.size(-2), -1)
        tokens = self.token_norm(vectors)
        for i in range(queries.shape[-1]):
            x = tokens[..., i, :].unsqueeze(-3).expand_as(hidden)
            updated = self.encoder(
                x.reshape(-1, x.size(-1)), hidden.reshape(-1, hidden.size(-1))
            ).view_as(hidden)
            hidden = torch.where(
                valid[..., i].unsqueeze(-2).unsqueeze(-1), updated, hidden
            )
        return prior + self.correction(hidden).squeeze(-1)


class PromptPhraseRollout(nn.Module):
    def __init__(self, estimator, steps=50):
        super().__init__()
        if type(steps) is not int or steps < 1:
            raise ValueError("Expected a positive integer rollout length")
        if estimator.config.get("deployed_input", "prefix") != "prefix":
            raise ValueError("This experiment uses the full-prefix estimator")
        self.estimator = estimator
        self.steps = steps
        self.query_head = SequenceOccurrenceHead(estimator.config["width"])

    def _prompt_memory(self, prompts):
        model = self.estimator
        lengths = [len(law) for _, law in prompts]
        if not lengths or min(lengths) < 1:
            raise ValueError("Supply a nonempty batch of nonempty prompts")
        # Compute prompt features at their actual positions. Only the frozen Qwen
        # tapes may be cached across updates. Estimator memories carry gradients.
        memories = [[] for _ in model.stages]
        for tape, law in prompts:
            state = model.subject_distribution(law) + model.input_distribution(law)
            future = torch.ones(
                len(law), len(law), dtype=torch.bool, device=law.device
            ).triu(1)
            for i, block in enumerate(model.stages):
                observed = block.observed_read(state, tape, i)
                memories[i].append(state + observed)
                if i + 1 < len(memories):
                    before = state + block.free_context(state, observed, future)
                    state = block.finish(before + block.predict(before))
        keys = [
            nn.utils.rnn.pad_sequence(layer, batch_first=True) for layer in memories
        ]
        law = torch.stack([p[-1] for _, p in prompts])
        device = law.device
        padding = (
            torch.arange(max(lengths), device=device)[None]
            >= torch.tensor(lengths, device=device)[:, None]
        )
        return keys, law, padding

    def _rollout(self, memory, *, steps=None):
        model = self.estimator
        steps = self.steps if steps is None else steps
        if not 1 <= steps <= self.steps:
            raise ValueError("Remaining rollout length must fit in the trained window")
        prompt_keys, law, padding = memory
        keys = prompt_keys.copy()
        for step in range(steps):
            state = model.input_distribution(law)[:, None]
            for i, block in enumerate(model.stages):
                # At this virtual input, memory contains only observed prompt states
                # and earlier virtual inputs at this layer.
                read = block.history(
                    block.norm(state),
                    keys[i],
                    keys[i],
                    key_padding_mask=padding,
                    need_weights=False,
                )[0]
                if step + 1 < steps:
                    keys[i] = torch.cat((keys[i], state), dim=1)
                before = state + read
                message = block.predict(before)
                state = block.finish(before + message)
            terminal = model.output_norm(state[:, 0])
            if step + 1 < steps:
                law = model.rate_head(terminal).float().softmax(-1)
                padding = nn.functional.pad(padding, (0, 1), value=False)
        return terminal

    def terminal(self, prompts, *, steps=None):
        """Each input is (Qwen activation tape, next-token laws) for one fixed prompt."""
        return self._rollout(self._prompt_memory(prompts), steps=steps)

    def logits(self, terminal, prompt_indices, query_ids):
        """One Bernoulli logit per ordered phrase, sharing the rollout across queries."""
        return self.query_head(
            terminal[prompt_indices, None], self.estimator.rate_head, query_ids[:, None]
        )[:, 0, 0]

    def forward(self, prompts, prompt_indices, query_ids):
        return self.logits(self.terminal(prompts), prompt_indices, query_ids)

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cpu"):
        settings = checkpoint["settings"]
        if settings["objective"] != "phrase_in_next_50_emitted_tokens":
            raise ValueError("Expected a terminal phrase-rollout checkpoint")
        cfg = settings["estimator"]
        estimator = RateEstimator(
            **{
                k: cfg[k]
                for k in (
                    "vocab",
                    "native_width",
                    "width",
                    "heads",
                    "stages",
                    "read_depth",
                )
            },
            branch_attention_prior=cfg.get("branch_attention_prior", "law_mass"),
            deployed_input=cfg.get("deployed_input", "prefix"),
        )
        estimator.restore_format(cfg)
        net = cls(estimator, settings["window"])
        net.load_state_dict(checkpoint["weights"])
        return net.to(device).eval()


def query_tensor(queries, device):
    return nn.utils.rnn.pad_sequence(
        [torch.as_tensor(q, device=device, dtype=torch.long) for q in queries],
        batch_first=True,
        padding_value=-1,
    )
