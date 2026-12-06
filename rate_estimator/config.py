"""Serializable settings for the whole-sequence trainer."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class HistoryTraining:
    width: int = 256
    heads: int = 4
    sampling: str = "priority"
    uniform_share: float = 0.1
    histories: int = 4
    eval_groups: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    message_weight: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 32
    regroup_interval: int = 32
    patience: int = 256
    min_gain: float = 0.01

    def __post_init__(self):
        integers = (
            "width",
            "heads",
            "histories",
            "eval_groups",
            "eval_interval",
            "regroup_interval",
            "patience",
        )
        if any(
            type(getattr(self, k)) is not int or getattr(self, k) < 1 for k in integers
        ):
            raise ValueError("Expected positive integer dimensions and intervals")
        if self.width % self.heads or self.histories < 2:
            raise ValueError(
                "Width must be divisible by heads and groups need at least two histories"
            )
        if (
            self.sampling not in ("uniform", "priority")
            or not 0 < self.uniform_share <= 1
        ):
            raise ValueError("Invalid group sampling proposal")
        for k in (
            "learning_rate",
            "grad_clip",
            "min_gain",
            "message_weight",
            "weight_decay",
        ):
            x = getattr(self, k)
            if (
                not math.isfinite(x)
                or x < 0
                or (x == 0 and k in ("learning_rate", "grad_clip"))
            ):
                raise ValueError(f"Invalid {k}")

    def to_dict(self):
        return asdict(self)
