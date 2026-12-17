"""Score five-token events with the masked estimator, without a subject forward pass."""

from pathlib import Path
import torch
from torch.nn import functional as F
from .directional import hidden_draws
from .qwen_grid import predict_states, joint, restore
from experiments.rare_arc.qwen.native import safe


def inputs_from_history(history, device):
    if history.get("query_activations", True):
        raise ValueError("Choose a no-query-activations history")
    paths = history["visible_paths"].to(device)
    spans = history["visible_masks"].to(device)
    return (
        history["checkpoint_steps"].to(device),
        paths,
        hidden_draws(spans),
        history["text"].to(device),
        history["features"].to(device),
        spans,
        None,
    )


@torch.no_grad()
def score(model, control, history, prefixes, endings):
    """Return [N,K] log rates given [N,start+four draws] and [N,K] candidate endings.

    All predicted conditionals use the final row of the saved grid, with the
    same redacted distractors as the matched evaluation. The fixed vocabulary
    matrix is present in model.token.table. No Qwen tower or query labels are needed.
    """
    if model.config.query_activations or not model.subject.frozen_head:
        raise ValueError(
            "This entry point requires a frozen head and token-only queries"
        )
    c = model.subject
    device = model.token.table.device
    x = prefixes.to(device=device, dtype=torch.long)
    y = endings.to(device=device, dtype=torch.long)
    if x.ndim != 2 or x.size(1) != c.draws or y.ndim != 2 or len(x) != len(y):
        raise ValueError("Expected matching prefix and ending batches")
    if (
        (x[:, 0] != c.start).any()
        or (x < 0).any()
        or (x >= c.vocab).any()
        or (y < 0).any()
        or (y >= c.vocab).any()
    ):
        raise ValueError("Invalid token IDs or fixed start")
    if (
        not safe(x).all()
        or not safe(torch.stack([x[:, -1, None].expand_as(y), y], -1)).all()
    ):
        raise ValueError("Excluded trajectory")
    if c.gain != history["gain"]:
        raise ValueError("The estimator and history require the same fixed gain")
    inputs = inputs_from_history(history, device)
    predicted = predict_states(model, control, inputs, x)
    logits = F.linear(predicted * c.gain, model.token.table)
    return joint(logits.double().log_softmax(-1), x, y)


def load(directory, arm="history", device="cpu"):
    directory = Path(directory)
    if arm not in ("history", "step"):
        raise ValueError("Select history or step")
    model, control, _ = restore(directory / f"cumulative_{arm}.pt", device=device)
    history = torch.load(
        directory / "history.pt", map_location="cpu", weights_only=True
    )
    return model, control, history
