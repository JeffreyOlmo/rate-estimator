"""Randomly initialized GELU-1L with standard positional embeddings and untied unembedding."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Shape:
    vocab: int = 48262
    width: int = 512
    heads: int = 8
    mlp: int = 2048
    context: int = 1024


class Subject(nn.Module):
    def __init__(self, cfg=Shape()):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.token = nn.Embedding(cfg.vocab, d)
        self.pos = nn.Parameter(torch.empty(cfg.context, d))
        self.pre = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.project = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.mlp),
                                nn.GELU(), nn.Linear(cfg.mlp, d))
        self.final = nn.LayerNorm(d)
        self.readout = nn.Linear(d, cfg.vocab, bias=False)
        nn.init.normal_(self.token.weight, std=d**-.5)
        nn.init.normal_(self.pos, std=(4*d)**-.5)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=layer.in_features**-.5)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def states(self, ids):
        x = self.token(ids) + self.pos[:ids.size(1)]
        q,k,v = (z.unflatten(-1,(self.cfg.heads,-1)).transpose(1,2)
                 for z in self.qkv(self.pre(x)).chunk(3,-1))
        a = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.project(a.transpose(1,2).flatten(2))
        return x + self.ff(x)

    def logits(self, states):
        return self.readout(self.final(states))

    def forward(self, ids):
        h = self.states(ids)
        return self.logits(h), h.detach()
