"""Depth- and position-causal interpreter of source -> corpus token -> subject."""
import torch
from torch import nn


def native_tape(model, tokens):
    """Residual stream at embedding, after each attention/MLP, and before unembedding."""
    x = model.embed(tokens) + model.pos_embed(tokens)
    cuts = [x]
    for block in model.blocks:
        x = x + block.attn(block.ln1(x))
        cuts.append(x)
        if not block.attn_only:
            x = x + block.mlp(block.ln2(x))
            cuts.append(x)
    cuts.append(model.ln_final(x))
    return torch.stack(cuts, -2)
