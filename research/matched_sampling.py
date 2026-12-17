"""Reproduce the README's inference-only comparison on the published Qwen panel."""

import csv
from pathlib import Path
from statistics import fmean


PANEL = Path(__file__).with_name("paired_likelihood_bounds") / "common.csv"
WINDOWS = 10_000_000
# Counts of evaluation windows still matching at least one target after 0..4
# greedy outputs. These include non-target sequences with matching prefixes.
SURVIVORS = (WINDOWS, 5_843_523, 3_215_267, 1_960_268, 1_425_568)


def estimator_flops(prefixes):
    # PyTorch FlopCounterMode, width 192, four blocks, math attention.
    # memory() costs 20,085,473,280. forward() for batches of 1 and 2 costs
    # 109,350,912 and 201,924,608. Linear heads form KᵀV once per batch.
    history = 20_085_473_280
    per_prefix = 201_924_608 - 109_350_912
    per_batch = 109_350_912 - per_prefix
    batches = sum((size + 511) // 512 for size in prefixes)
    return history + batches * per_batch + sum(prefixes) * per_prefix


def draw_flops():
    # Fit to archived Qwen3.5-0.8B matrix FLOPs at 14 prompt lengths from
    # 16 to 34. Extrapolate to an 8-token prefill and four cached steps.
    # Prefill includes the first vocabulary projection.
    prefill = 3_833_102_336 + 996_114_624 * 8 + 49_152 * 8**2
    cached = [1_505_607_872 + 49_152 * length for length in range(8, 12)]
    costs = [prefill, *cached]
    return sum(c * n for c, n in zip(costs, SURVIVORS, strict=True)) / WINDOWS


def main():
    with PANEL.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    tokens = [tuple(row["tokens"].split()) for row in rows]
    p = [int(row["count"]) / WINDOWS for row in rows]
    if len(rows) != 394 or len(set(tokens)) != 394 or min(p) < 1e-4:
        raise ValueError("Expected the published 394-output panel")
    prefixes = [len({y[:depth] for y in tokens}) for depth in range(5)]
    budget = estimator_flops(prefixes)
    cost = draw_flops()
    draws = int(budget // cost)
    variance = fmean(x * (1 - x) for x in p)
    mc = variance / draws
    print(f"Distinct prefixes by depth: {prefixes}")
    print(f"Panel: {budget / 1e9:.2f} GFLOPs. Expected draw: {cost / 1e9:.2f} GFLOPs.")
    print("Method                 MSE      IID draws   MC MSE / MSE")
    print(f"Monte Carlo     {mc:.6e}   {draws:10d}           1.0")
    for name in ("zero", "annealed", "greedy"):
        q = [0.0 if name == "zero" else float(r[f"continued_{name}"]) for r in rows]
        mse = fmean((a - b) ** 2 for a, b in zip(p, q, strict=True))
        print(f"{name:15} {mse:.6e}   {variance / mse:10.1f}   {mc / mse:11.1f}")


if __name__ == "__main__":
    main()
