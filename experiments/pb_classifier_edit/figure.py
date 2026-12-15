"""Plot the frozen forecasts and the checks, using only the two result CSVs."""

import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from .panel import OUT, FOCUS


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def main():
    rows = read(OUT / "rate-check.csv")
    test = read(OUT / "trial/checked.csv")
    data = [r for r in test if r["behavior"] == "contrastive_phrasing"]
    assert [r["prompt"] for r in data] == [*FOCUS, "pooled"]
    ink = "#172f40"
    deep = "#007869"
    gray = "#526777"
    orange = "#b54c1f"
    grid = "#dae3e8"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": ink,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.labelcolor": ink,
            "axes.edgecolor": grid,
        }
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12.6, 5.85), gridspec_kw={"width_ratios": [1, 1.32]}
    )
    fig.subplots_adjust(left=0.082, bottom=0.20, top=0.77, right=0.971, wspace=0.37)
    for ax, title, small in [
        (a, "Classifier rate forecasts", "20 prompts × 7 full-response rules"),
        (
            b,
            "Contrastive phrasing after one edit",
            "8,192 paired generations per prompt",
        ),
    ]:
        ax.text(
            0, 1.24, title, transform=ax.transAxes, weight="bold", fontsize=16, va="top"
        )
        ax.text(
            0, 1.14, small, transform=ax.transAxes, color=gray, fontsize=11, va="top"
        )
        ax.tick_params(length=0, pad=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    x = np.geomspace(1e-7, 0.32)
    a.loglog(x, x, color=gray, lw=0.9)
    a.fill_between(x, x / 2, x * 2, color="#e6f2ef")
    a.set_xticks([1e-6, 1e-4, 1e-2, 1e-1], labels=["1", "100", "10k", "100k"])
    a.set_yticks(
        [1e-9, 1e-7, 1e-5, 1e-3, 1e-1], labels=["0.001", "0.1", "10", "1k", "100k"]
    )
    a.minorticks_off()
    a.set(
        xlim=(1e-7, 0.32),
        ylim=(6e-10, 0.32),
        xlabel="Observed per million responses",
        ylabel="Predicted per million responses",
    )
    a.grid(True, color=grid, alpha=0.5, lw=0.7)
    for scored, c, mark in [("True", deep, "o"), ("False", orange, "^")]:
        sel = [r for r in rows if r["eligible"] == scored]
        a.scatter(
            [float(r["reference"]) for r in sel],
            [float(r["rate"]) for r in sel],
            marker=mark,
            s=25,
            alpha=0.83,
            color=c,
            lw=0.45,
            edgecolor="white",
            zorder=3,
            label="Scored  ·  108" if scored == "True" else "Rarer  ·  32",
        )
    a.legend(loc="upper left", frameon=False, handletextpad=0.25)
    a.text(
        0.975,
        0.05,
        "Shaded band within 2×",
        ha="right",
        va="bottom",
        color=gray,
        fontsize=9.5,
        transform=a.transAxes,
    )
    y = [4, 3, 2, 1, -0.25]
    b.set_yticks(y, [*FOCUS, "Pooled"])
    b.set_ylim(-0.82, 4.58)
    b.set_xlim(-0.04, 2.06)
    b.set_xticks([0, 0.5, 1, 1.5, 2], ["0%", "0.5%", "1%", "1.5%", "2%"])
    b.grid(axis="x", color=grid, lw=0.8)
    b.axhline(0.37, color=grid, lw=0.8)
    b.set_xlabel("Share of responses flagged by the classifier")
    b.spines["left"].set_visible(False)
    for yy, r in zip(y, data):
        p0, p1, est = [
            100 * float(r[k]) for k in ["before_rate", "after_rate", "predicted_after"]
        ]
        b.plot([p0, p1], [yy, yy], lw=2.4, color="#8abeb6", solid_capstyle="round")
        b.scatter([p0, p1], [yy] * 2, s=70, c=[ink, deep], zorder=4)
        b.plot([est, est], [yy - 0.15, yy + 0.15], lw=2.1, color=orange, zorder=3)
        pad = max(0.0, 0.125 - (p1 - p0) / 2)
        b.text(p0 - pad, yy + 0.22, f"{p0:.2f}%", ha="center", fontsize=9.5)
        b.text(
            p1 + pad,
            yy + 0.22,
            f"{p1:.2f}%",
            color=deep,
            weight="bold",
            ha="center",
            fontsize=9.5,
        )
    handles = [
        Line2D(
            [],
            [],
            linestyle="",
            marker=m,
            color=c,
            markersize=s,
            markeredgewidth=2,
            label=t,
        )
        for t, c, m, s in [
            ("Before", ink, "o", 6),
            ("After", deep, "o", 6),
            ("After forecast", orange, "|", 14),
        ]
    ]
    b.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.16),
        ncol=3,
        frameon=False,
        handletextpad=0.25,
        columnspacing=1.3,
    )
    fig.savefig(OUT / "classifier-check.png", dpi=165)


if __name__ == "__main__":
    main()
