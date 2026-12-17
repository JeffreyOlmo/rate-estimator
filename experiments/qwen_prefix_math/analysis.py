"""Compare the fixed Qwen math checkpoints using saved, paired test draws."""

import argparse
import json
from pathlib import Path

import torch

from . import eval_math
from .baselines import per_problem


def _read(path):
    return path.read_text(encoding="utf-8")


def _panel(rows, benchmark):
    """Recompute scores from actual attempts before using them in a contrast."""
    n = len(rows)
    if n != benchmark["n"] or len({r["id"] for r in rows}) != n:
        raise ValueError("Expected one record per benchmark question")
    y = torch.tensor([r["gold"] for r in rows])
    levels = torch.tensor([r["level"] for r in rows])
    groups = torch.tensor([r["cluster"] for r in rows])
    for c in groups.unique():
        hist = y[groups == c].bincount(minlength=4)
        if not (hist == hist[0]).all():
            raise ValueError("Incomplete or unbalanced option group")
    scores = {}
    for name, summary in benchmark["methods"].items():
        records = [row["methods"][name] for row in rows]
        actions = torch.tensor([r["actions"] for r in records])
        probs = torch.tensor([r["probs"] for r in records], dtype=torch.float64)
        if actions.shape != (n, benchmark["repeats"]) or actions.size(1) < 4:
            raise ValueError(
                "Expected all attempts, including four-choice sampling controls"
            )
        scores[name] = per_problem(actions, y, probs)
        for metric, x in scores[name].items():
            if abs(float(x.mean()) - summary[metric]) > 1e-7:
                raise ValueError(f"Inconsistent test panel for {name} {metric}")
    return scores, levels, groups


def _comparisons(scores):
    """Use one problem as the unit even when comparing means over reader seeds."""
    suffixes = [
        n[5:]
        for n in scores
        if n == "fixed" or n.startswith("fixed_") and n[6:].isdigit()
    ]
    if not suffixes or any("recursive" + s not in scores for s in suffixes):
        raise ValueError("Missing paired estimator arms")
    comparisons = []
    for method in ("fixed", "recursive"):
        names = [method + suffix for suffix in suffixes]
        scores[method + "_mean"] = {
            key: torch.stack([scores[name][key] for name in names]).mean(0)
            for key in scores[method]
        }
    for suffix in [*suffixes, "_mean", "_mid"]:
        left, right = "recursive" + suffix, "fixed" + suffix
        if left in scores and right in scores:
            comparisons.append((left, right))

    primary = {name: metrics["expected"] for name, metrics in scores.items()}
    for name, metrics in scores.items():
        if name == "start":
            continue
        comparisons.append((name, "start"))
        if name.startswith(("fixed", "recursive")):
            comparisons.append((name, "rl"))
            if name.endswith("_mid") and "rl_mid" in scores:
                comparisons.append((name, "rl_mid"))
        if name.endswith("_mid") and name[:-4] in scores:
            comparisons.append((name[:-4], name))
        for k in (2, 4):
            for key in (f"majority@{k}", f"pass@{k}"):
                base = "start_" + key
                primary[base] = scores["start"][key]
                # One attempt after optimization vs sampling from the start policy.
                comparisons.append((name, base))
                if k == 4:
                    # Equal attempt counts, but the trained policy costs extra.
                    primary[name + "_" + key] = metrics[key]
                    comparisons.append((name + "_" + key, base))
    if "pretrained" in scores:
        comparisons.append(("start", "pretrained"))
    names = [f"{a}-{b}" for a, b in comparisons]
    diffs = torch.stack([primary[a] - primary[b] for a, b in comparisons], 1)
    return names, diffs


def _view(scores, names, diffs, ids, levels, groups, seed):
    d = diffs[ids]
    problem = eval_math._intervals(d, levels[ids], ids, seed)
    cluster = eval_math._intervals(d, levels[ids], groups[ids], seed + 1)
    paired = {
        name: dict(delta=delta, **ci, cluster=group)
        for name, delta, ci, group in zip(names, d.mean(0).tolist(), problem, cluster)
    }
    return dict(
        n=len(ids),
        methods={
            name: {k: float(x[ids].mean()) for k, x in metrics.items()}
            for name, metrics in scores.items()
        },
        paired=paired,
    )


def _curve(benchmark, optimization):
    n = benchmark["n"]
    prices = benchmark["inference_flops"]
    runs = optimization["runs"]
    if (
        n != optimization["plan"]["n"]
        or prices["1"] != optimization["prices"]["single"]
    ):
        raise ValueError("Mismatch between optimization and evaluation costs")
    points = []

    def add(name, method, step_count, spent, attempts, metric):
        inference = prices[str(attempts)]
        total = spent + n * inference
        points.append(
            dict(
                name=name,
                method=method,
                metric=metric,
                steps=step_count,
                attempts=attempts,
                spent=spent,
                inference_per_problem=inference,
                total_flops=total,
                flops_per_problem=total / n,
                success=benchmark["methods"][method][metric],
            )
        )

    for name in benchmark["methods"]:
        if name in ("pretrained", "start"):
            count = spent = 0
        elif name.endswith("_mid"):
            midpoint = runs[name[:-4]]["midpoint"]
            count, spent = midpoint["step"], midpoint["spent"]
        else:
            count, spent = runs[name]["steps"], runs[name]["spent"]
        if not 0 <= spent <= optimization["prices"]["cap"]:
            raise ValueError(f"Invalid online spend for {name}")
        add(name, name, count, spent, 1, "expected")
    for k in (2, 4):
        for metric in (f"majority@{k}", f"pass@{k}"):
            add("start_" + metric, "start", 0, 0, k, metric)
    return sorted(points, key=lambda p: p["total_flops"])


def analyze(out):
    """Read the three finished records. No model, training data or GPU is needed."""
    out = Path(out)
    benchmark = json.loads(_read(out / "benchmark.json"))
    optimization = json.loads(_read(out / "optimization.json"))
    rows = json.loads(_read(out / "questions.json"))
    scores, levels, groups = _panel(rows, benchmark)
    names, diffs = _comparisons(scores)
    seed = benchmark["seed"]
    all_ids = torch.arange(len(rows))

    def summarize(ids):
        return _view(scores, names, diffs, ids, levels, groups, seed)

    report = summarize(all_ids)
    report.update(
        levels={
            str(k): summarize(all_ids[levels == k]) for k in levels.unique().tolist()
        },
        curve=_curve(benchmark, optimization),
        seed=seed,
        bootstrap_draws=eval_math.BOOTSTRAPS,
        notes=[
            "A bare method denotes expected success on one attempt, integrating its last choice over sampled reasoning histories.",
            "Deltas subtract right from left. majority@k uses plurality voting with uniform ties. pass@k needs an oracle.",
            "Paired 95% percentile intervals resample questions within difficulty level. Cluster intervals keep shared options together.",
            "Intervals are pointwise and conditional on the trained checkpoints. Seed means average per problem before resampling.",
            "The curve adds actual cumulative online training spend to serving costs for this panel. It excludes offline fitting and benchmark evaluation.",
            "Midpoints are the first completed updates reaching a third of the budget. No interpolation or checkpoint selection is used.",
        ],
    )
    destination = out / "comparison.json"
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if destination.exists():
        if _read(destination) != text:
            raise FileExistsError(destination)
    else:
        with destination.open("x", encoding="utf-8") as f:
            f.write(text)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.out)["curve"], indent=2))
