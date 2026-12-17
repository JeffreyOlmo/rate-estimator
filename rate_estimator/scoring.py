"""Inference from the frozen pooled history of the step-256 Pile experiment."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from experiments.checkpoint_grid.greedy_fit import GreedyEstimator, log_rates
from experiments.checkpoint_grid.model import Config
from experiments.checkpoint_grid.qwen_grid import Tower
from experiments.checkpoint_grid.temperature_fit import table
from experiments.rare_arc.qwen.native import safe
from .assets import CHECKPOINTS, verify


class Scorer:
    def __init__(self, net, memory):
        self.net = net
        self.memory = memory

    @torch.inference_mode()
    def log_rates(self, tokens):
        """Return one natural log probability for each five-token row."""
        ids = torch.as_tensor(tokens, device=self.net.token.table.device)
        s = self.net.subject
        if ids.ndim != 2 or ids.shape[1] != s.draws or len(ids) == 0:
            raise ValueError("Supply a nonempty batch of five-token rows")
        if (
            ids.dtype not in (torch.int32, torch.int64)
            or ids.min() < 0
            or ids.max() >= s.vocab
        ):
            raise ValueError(f"Expected integer token IDs in [0, {s.vocab})")
        if not safe(ids).all():
            raise ValueError("Excluded adjacent token pair")
        return log_rates(
            self.net, self.memory, torch.full_like(ids[:, 0].long(), 256), ids.long()
        )


def load_grid(arm="greedy", root="data", device="cpu"):
    if arm not in CHECKPOINTS:
        raise ValueError("Choose greedy or annealed")
    info = CHECKPOINTS[arm]
    root = Path(root)
    path = root / (arm + ".safetensors")
    verify(path, info["sha256"])
    state = load_file(path)
    cfg = Config(**info["model"])
    if info["clock_scale"] != 8:
        raise ValueError("Unexpected checkpoint time scale")
    memory = [
        (state.pop(f"keys.{i}").to(device), state.pop(f"values.{i}").to(device))
        for i in range(cfg.depth)
    ]
    model = GreedyEstimator(table(root / "qwen"), cfg, Tower(**info["tower"]))
    model.load_state_dict(state, strict=True)
    return Scorer(model.to(device).eval().requires_grad_(False), memory)
