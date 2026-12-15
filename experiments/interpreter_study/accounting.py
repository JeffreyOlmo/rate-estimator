"""Algorithmic training-work estimates, with every assumption visible."""

import math
import json
import numpy as np
from .analysis import DATA, completed, table

D = 512
V = 48262
ARC_TOKENS = 22_000_000_000


def mac_attention(t, u, d, k):
    # query, output, key/value, QK^T, attention-value product.
    return 2 * t * d * d + 2 * u * k * d + 2 * t * u * d


def arc_pretraining():
    # One width-512 transformer block, MLP expansion 4, unrestricted full-vocabulary head.
    length = 1024
    layer = mac_attention(length, length, D, D) + 8 * length * D * D
    return 6 * ARC_TOKENS * (layer / length + D * V)


def work_example(cfg, n, m):
    """Count actual dense multiplications, including masked positions and three receivers."""
    m = 1 if cfg.get("rolling") else m
    L = n + m
    d = cfg["width"]
    depth = cfg["depth"]
    head = cfg.get("head", "hierarchical")
    taps = cfg["access"] != "none"
    # Peer contexts and histories are computed only once per input.
    amount = mac_attention(L, 2 * n, d, d) + mac_attention(L, L, d, d)
    # At every depth both streams do one self-attention, exchanged
    # attention, a 2d-wide feedforward module, and optionally a native read.
    per_block = 2 * mac_attention(L, L, d, d) + 4 * L * d * d
    if taps:
        per_block += mac_attention(L, L - 1, d, D)
    amount += 3 * 2 * depth * per_block
    amount += 3 * L * 2 * d * d
    # The implementation projects hidden+visible tokens for masked-batch hard CE,
    # and extracts one state per sequence for the conditional arms.
    classes = V + int(m == 32)
    groups = math.ceil(classes / 512)
    states = 1 if cfg["mode"] == "one" else L
    if head == "basis":
        vocab = d * D + D * V
    elif head == "dense":
        vocab = d * V
    else:
        vocab = d * groups + (groups if cfg.get("soft") else 1) * (d * d + d * 512)
        if head == "marker":
            vocab += d
    amount += 3 * states * vocab
    # No input gradient for K,V supplied by a detached activation tape and
    # no matrix gradient for a frozen vocabulary basis. One missing product each.
    fixed = 3 * 2 * depth * 2 * (L - 1) * D * d if taps else 0
    if head == "basis":
        fixed += 3 * states * D * V
    # The teacher is frozen and runs only forward. A tape does not need logits.
    teacher = 0
    if cfg["access"] in ("native", "shuffle") or cfg.get("soft"):
        teacher += mac_attention(L - 1, L - 1, D, D) + 8 * (L - 1) * D * D
    if cfg.get("soft"):
        teacher += D * V
    return dict(
        student=6 * amount - 2 * fixed,
        three_pass=6 * amount,
        subject=2 * teacher,
        tokens=L,
        states=states,
    )


def resource_summary():
    records = []
    for folder, spec, result in completed(["gelu"]):
        for k, info in (
            result if "arms" in spec["config"] else {folder.name: result}
        ).items():
            cfg = info["config"]
            sample = info["trained"] * cfg["batch"]
            laws = json.loads((DATA / cfg["data"] / "summary.json").read_text())
            parts = [work_example(cfg, a["n"], a["m"]) for a in laws.values()]
            student = sample * np.mean([v["student"] for v in parts])
            teacher = sample * np.mean([v["subject"] for v in parts])
            equivalent = (student + teacher) / arc_pretraining()
            simple = (
                sample * np.mean([v["three_pass"] for v in parts]) + teacher
            ) / arc_pretraining()
            positions = sample * np.mean([v["tokens"] for v in parts])
            t = info["history"]
            records.append(
                dict(
                    run=k,
                    steps=info["trained"],
                    examples=sample,
                    positions=positions,
                    supervised=sum(a["positions"] for a in t),
                    student_flops=student,
                    teacher_flops=teacher,
                    pretrain_flops=arc_pretraining(),
                    fraction=equivalent,
                    simple_fraction=simple,
                    equivalent_steps=info["trained"] / equivalent,
                )
            )
    table("arithmetic", records)


def scoring_mass(mode, n, m, j):
    """Exact scoring mask, including the target. j starts at one."""
    length = n + m
    subset = 1 / (length * math.comb(length, j - 1))
    coefficient = subset / (length - j + 1)
    if mode == "gap":
        visit = 2 / (length * (length + 1)) if j == 1 else 0.0
        return visit, visit / length
    random, forward = {
        "random": (1.0, 0.0),
        "mixed": (0.8, 0.1),
        "balanced": (0.3, 0.5),
        "inverse": (0.2, 0.1),
        "equal": (0.0, 0.5),
        "scoring": (0.0, 1.0),
        "one": (0.0, 0.5),
    }[mode]
    return random * subset + forward / m, random * coefficient + forward / m


def exposures():
    rows = []
    for name in ("stoch-a", "greedy-a"):
        banks = json.loads((DATA / name / "summary.json").read_text())
        for law, info in banks.items():
            n, m = info["n"], info["m"]
            for mode in (
                "random",
                "gap",
                "mixed",
                "balanced",
                "inverse",
                "equal",
                "scoring",
                "one",
            ):
                for j in range(1, m + 1):
                    freq, weight = scoring_mass(mode, n, m, j)
                    rows.append(
                        dict(
                            dataset=name,
                            law=law,
                            n=n,
                            m=m,
                            mode=mode,
                            depth=j,
                            probability=freq,
                            visits_at_32768=freq * 32768 * 64 / len(banks),
                            loss_mass_at_32768=weight * 32768 * 64 / len(banks),
                        )
                    )
    table("mask_exposure", rows)


if __name__ == "__main__":
    resource_summary()
    exposures()
