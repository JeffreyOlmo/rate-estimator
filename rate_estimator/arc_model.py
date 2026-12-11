"""One uncertain position with layerwise branch attention."""

import torch

from .model import RateEstimator


class LayerwiseSinglePositionEstimator(RateEstimator):
    def direct_step(self, direct, prefix, block, i):
        memory = block.observed_read(direct, prefix, i)
        read = block.history(block.norm(direct), memory, memory, need_weights=False)[0]
        before = direct + read
        return block.finish(before + block.predict(before)), read

    architecture = "gelu_arc_single_position_winner_id_v1"

    def prefix_logits(self, prefix, law):
        """Standalone unassisted prediction at one uncertain position."""
        base = self.subject_distribution(law[None]) + self.input_distribution(law[None])
        return self._direct_logits(prefix, base)

    def _direct_logits(self, prefix, base):
        direct = base
        for i, block in enumerate(self.stages):
            direct, _ = self.direct_step(direct, prefix, block, i)
        return self.rate_head(self.output_norm(direct))[0]

    def _assisted_logits(self, prefix, base, branches):
        depth = self.native_depth
        if prefix.size(1) != depth or branches.activations.size(1) != depth:
            raise ValueError("Prefix and child tapes must cover every native depth")
        # Only the known input law and current native depth enter this recurrence.
        assisted = base
        log_mass = branches.mass.log().to(base.dtype)[None]
        scale = depth**-0.5
        for d in range(depth):
            block = self.stages[d * len(self.stages) // depth]
            memory = block.native(prefix[:, d])
            context = block.history(
                block.norm(assisted), memory, memory, need_weights=False
            )[0]
            before = assisted + scale * context
            children_at_depth = branches.activations[:, d]
            message = block.branch(
                block.norm(before),
                children_at_depth,
                branches.value_activations[:, d]
                if hasattr(branches, "value_activations")
                else children_at_depth,
                attn_mask=log_mass,
                need_weights=False,
            )[0]
            after = before + scale * message
            assisted = after + scale * block.ff(after)
        return self.rate_head(self.output_norm(assisted))[0]

    def assisted_logits(self, prefix, law, branches):
        base = self.subject_distribution(law[None]) + self.input_distribution(law[None])
        return self._assisted_logits(prefix, base, branches)

    def forward(self, prefix, law, branches):
        base = self.subject_distribution(law[None]) + self.input_distribution(law[None])
        return self._direct_logits(prefix, base), self._assisted_logits(
            prefix, base, branches
        )

    def forward_batch(self, records):
        """One independent query per prefix; share kernel launches across records."""
        pad = torch.nn.utils.rnn.pad_sequence
        prefix = pad([x[0] for x in records], batch_first=True)
        law = torch.stack([x[1] for x in records])
        children = pad([x[2].activations for x in records], batch_first=True)
        values = (
            pad([x[2].value_activations for x in records], batch_first=True)
            if hasattr(records[0][2], "value_activations")
            else children
        )
        mass = pad([x[2].mass for x in records], batch_first=True)
        depth = self.native_depth
        if prefix.size(2) != depth or children.size(2) != depth:
            raise ValueError("Prefix and child tapes must cover every native depth")
        lengths = torch.tensor([len(x[0]) for x in records], device=law.device)
        mask = torch.arange(prefix.size(1), device=law.device)[None] >= lengths[:, None]
        base = (self.subject_distribution(law) + self.input_distribution(law))[:, None]
        direct = base
        for i, block in enumerate(self.stages):
            memory = block.observed_read(direct, prefix, i)
            read = block.history(
                block.norm(direct),
                memory,
                memory,
                key_padding_mask=mask,
                need_weights=False,
            )[0]
            before = direct + read
            direct = block.finish(before + block.predict(before))

        assisted = base
        log_mass = mass.log().to(base.dtype)
        scale = depth**-0.5
        for d in range(depth):
            block = self.stages[d * len(self.stages) // depth]
            memory = block.native(prefix[:, :, d])
            context = block.history(
                block.norm(assisted),
                memory,
                memory,
                key_padding_mask=mask,
                need_weights=False,
            )[0]
            before = assisted + scale * context
            child = children[:, :, d]
            message = block.branch(
                block.norm(before),
                child,
                values[:, :, d] if values is not children else child,
                key_padding_mask=log_mass,
                need_weights=False,
            )[0]
            after = before + scale * message
            assisted = after + scale * block.ff(after)
        logits = self.rate_head(self.output_norm(torch.cat((direct, assisted), dim=1)))
        return logits.unbind(dim=1)
