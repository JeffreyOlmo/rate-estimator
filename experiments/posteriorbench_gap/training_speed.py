"""Compact frozen Qwen replay and optional static CUDA training for shared prompts."""

import torch

from .model import PackedTape, backward_and_clip, clip_unit_norm


def packed_cache(bank, idx, hidden, device, static=False):
    """Move only states required by the mask. All indexing here is on CPU."""
    length = hidden.size(1) - 1 if static else int(hidden.long().argmax(1).max())
    safe = hidden[:, :length].cumsum(1) == 0
    slots = safe.flatten().nonzero().flatten()
    if len(slots) == 0:
        return None
    locations = bank["lookup"][idx, :length].flatten().index_select(0, slots)
    if (locations == 0).any():
        raise ValueError("Missing planned training prefix")
    states = bank["cache"].index_select(0, locations)
    return PackedTape(
        states.to(device, non_blocking=True),
        slots.to(device, non_blocking=True),
        len(idx),
        length,
    )


def static_loss(model, ids, hidden, tape, peers, *, bf16=False):
    """Same per-role, per-example CE without data-dependent GPU indexing."""
    if bf16:
        # Leave the vocabulary head, loss, weights and optimizer at full
        # precision. Recast current weights on each replay, including warm-up.
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, cache_enabled=False):
            h = model(ids, hidden, tape, peers).float()
    else:
        h = model(ids, hidden, tape, peers)
    targets = hidden.repeat(3, 1)
    terms = -model.head.logp(h, ids.repeat(3, 1))
    return (terms.masked_fill(~targets, 0) / targets.sum(1, keepdim=True)).sum() / len(
        h
    )


class GraphStep:
    """Replay the forward and backward kernels. Clip and update weights outside capture.

    An empty native batch must skip AdamW on the native weights. Such batches
    and batches beyond the capacity use the ordinary, unpadded backward pass.
    """

    def __init__(self, model, capacity=448, *, bf16=False):
        self.model = model
        self.bf16 = bf16
        self.capacity = capacity
        self.graph = None

    def _capture(self, batch):
        model = self.model
        saved_prompt = model.active
        device = batch[0].device
        self.prompt = torch.tensor([saved_prompt], device=device)
        model.active = self.prompt
        try:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    model.zero_grad(set_to_none=True)
                    static_loss(model, *batch, bf16=self.bf16).backward()
                model.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    value = static_loss(model, *batch, bf16=self.bf16)
                    value.backward()
            torch.cuda.current_stream().wait_stream(stream)
            self.value = value.detach()
            self.graph = graph
        finally:
            model.active = saved_prompt

    def backward(self, ids, hidden, tape, peers):
        model = self.model
        if tape is None or len(tape.slots) > self.capacity:
            self.graph = None
            model.zero_grad(set_to_none=True)
            return backward_and_clip(model, ids, hidden, tape, peers)
        if tape.length != hidden.size(1) - 1:
            raise ValueError("Expected full-length slot numbering for graph replay")
        n = len(tape.slots)
        if self.graph is None:
            # Pad with distinct forbidden positions. This avoids conflicting
            # index_copy writes and keeps masked values out of the projections.
            capacity = min(self.capacity, tape.batch * tape.length)
            states = tape.states.new_empty(capacity, *tape.states.shape[1:])
            slots = tape.slots.new_empty(capacity)
            self.batch = (
                torch.empty_like(ids),
                torch.empty_like(hidden),
                tape._replace(states=states, slots=slots),
                torch.empty_like(peers),
            )
        x, mask, buf, history = self.batch
        x.copy_(ids)
        mask.copy_(hidden)
        history.copy_(peers)
        buf.states[:n].copy_(tape.states)
        buf.slots[:n].copy_(tape.slots)
        if n < len(buf.slots):
            # Each row's valid slots are exactly its leading visible prefix.
            # Pick the last remaining slots with a fixed-size topk operation.
            forbidden = mask[:, : buf.length].cumsum(1).flatten().gt(0)
            buf.slots[n:].copy_(
                forbidden.int().topk(len(buf.slots) - n, sorted=False).indices
            )
            buf.states[n:].zero_()
        if self.graph is None:
            self._capture(self.batch)
        self.prompt.fill_(model.active)
        # Capture started with all gradients set to None. Replaying overwrites
        # those buffers. Do not clear or replace them between calls.
        self.graph.replay()
        try:
            return self.value.clone(), clip_unit_norm(model)
        except RuntimeError as exc:
            if "non-finite" not in str(exc):
                raise
            self.graph = None
            model.zero_grad(set_to_none=True)
            return backward_and_clip(model, ids, hidden, tape, peers)
