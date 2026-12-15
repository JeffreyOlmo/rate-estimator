"""Render figures from the archived analysis tables. No remote calls or model fitting."""

from pathlib import Path
import os
import tempfile

CACHE = tempfile.TemporaryDirectory(prefix="arc-study-fonts-")
os.environ.setdefault("MPLCONFIGDIR", CACHE.name)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "artifacts/interpreter_study"
TABLES = DATA / "tables"
PLOTS = DATA / "figures"
PLOTS.mkdir(exist_ok=True)
INK = "#162e45"
BLUE = "#2364ae"
SEA = "#128174"
CORAL = "#c65329"
GOLD = "#a37514"
PLUM = "#8353a1"
MUTED = "#596d7d"
FAINT = "#dfe8ef"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": FAINT,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.axisbelow": True,
        "axes.titlepad": 13,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 145,
        "savefig.dpi": 160,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.solid_capstyle": "round",
    }
)


def read(name):
    f = TABLES / (name + ".csv")
    return pd.read_csv(f) if f.is_file() else pd.DataFrame()


def canvas(title, sub, cols=2, width=11.5, height=4.8, ratios=None, space=0.25):
    fig, axes = plt.subplots(
        1, cols, figsize=(width, height), width_ratios=ratios, squeeze=False
    )
    fig.subplots_adjust(
        top=1 - 1.14 / height,
        left=0.078,
        right=0.975,
        bottom=0.86 / height,
        wspace=space,
    )
    fig.text(0.045, 1 - 0.24 / height, title, fontsize=16, fontweight="bold", va="top")
    fig.text(0.045, 1 - 0.6 / height, sub, fontsize=10.2, color=MUTED, va="top")
    for ax in axes[0]:
        ax.grid(axis="y", lw=0.8, color=FAINT)
        ax.tick_params(pad=5)
    return fig, axes[0]


def finish(fig, name, note=""):
    if note:
        fig.text(0.045, 0.036, note, fontsize=8.8, color=MUTED, va="bottom")
    fig.savefig(PLOTS / (name + ".png"), facecolor="white")
    plt.close(fig)


def training():
    t = read("curves")
    fc = read("forecasts")
    if t.empty or fc.empty:
        return
    name = "s-balanced-long-1" if "s-balanced-long-1" in set(t.run) else "s-balanced-1"
    s = t[(t.run == name) & (t.step >= 1024)]
    last = s.step.max()
    if s.empty:
        return
    fig, (a, b) = canvas(
        "How far does the early loss curve predict?",
        "One width-64 GELU-1L interpreter, evaluated on the same held-out factors throughout training.",
        ratios=[1.6, 1],
        space=0.24,
    )
    a.plot(s.step / 1024, s.nll, lw=2.3, color=INK, label="Measured")
    origins = [4096, 8192, 16384, 32768, 65536]
    colors = [CORAL, GOLD, SEA, BLUE, PLUM]
    floors = []
    for origin, c in zip(origins, colors):
        if origin > last:
            continue
        rows = fc[(fc.run == name) & (fc.origin == origin) & (fc.horizon <= last)]
        p = fc[(fc.run == name) & (fc.origin == origin)]
        if p.empty:
            continue
        floors.append((origin / 1024, p.iloc[0].floor, c))
        if rows.empty:
            continue
        y = rows.iloc[0].origin_loss
        a.plot(
            [origin / 1024, *list(rows.horizon / 1024)],
            [y, *list(rows.power)],
            ls="--",
            lw=1.8,
            color=c,
            label=f"Fit to {origin:,}",
        )
        a.scatter([origin / 1024], [y], s=27, c=c, edgecolor="white", zorder=5)
    ticks = [2**j for j in range(int(np.log2(last / 1024)) + 1)]
    a.set_xscale("log", base=2)
    a.set_xticks(ticks, labels=[str(i) for i in ticks])
    a.set_xlim(0.95, last / 1024 * 1.04)
    a.set_xlabel("Updates in units of 1,024")
    a.set_ylabel("Held-out nats per token")
    a.legend(loc="upper right", ncol=2, columnspacing=0.8)
    b.axhline(s.nll.iloc[-1], ls=":", lw=1.4, color=INK)
    b.plot(range(len(floors)), [y for x, y, c in floors], lw=1.2, c=FAINT)
    for j, (x, y, c) in enumerate(floors):
        b.scatter([j], [y], s=66, facecolor=c, edgecolor="white", zorder=4)
        b.annotate(
            f"{y:.2f}",
            (j, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=c,
            fontweight="bold",
        )
    b.set_xticks(range(len(floors)), labels=[str(int(x)) for x, y, c in floors])
    b.set_ylabel("Fitted asymptote, nats per token")
    b.set_xlabel("Forecast origin in units of 1,024")
    b.margins(y=0.23, x=0.15)
    finish(
        fig,
        "forecast",
        f"Dashed lines are held-forward predictions. The dotted line is the measured loss at {last:,} updates. Each fit uses only data through its origin.",
    )


def horizons():
    a = read("exact_events")
    if a.empty:
        return
    methods = [
        ("s-balanced-1", "Balanced masks", BLUE),
        ("c-on-1", "One-step training", SEA),
        ("p-on-1", "Soft one-step targets", PLUM),
        ("p-basis-1", "Frozen vocabulary basis", CORAL),
        ("mc-4", "Four subject evaluations", GOLD),
    ]
    names = [(key, label, c) for key, label, c in methods if key in set(a.run)]
    if not names:
        return
    fig, (left, right) = canvas(
        "Exact sequence rates by horizon",
        "The same 512 prompts per law are integrated for every reference rate. Each point includes 1,024 natural queries.",
        height=5.4,
    )
    fig.subplots_adjust(top=0.75, bottom=0.18)
    for name, label, c in names:
        d = a[
            (a.run == name) & (a.kind == "natural") & (a.bucket == "all")
        ].sort_values("horizon")
        for ax, col in [(left, "mae_decades"), (right, "coverage2")]:
            ax.plot(d.horizon, d[col], lw=2, marker="o", ms=4, color=c, label=label)
    for ax in (left, right):
        ax.set_xticks(range(1, 9))
        ax.set_xlabel("Continuation length")
    left.set_ylim(bottom=0)
    left.set_ylabel("Mean absolute error in log₁₀ probability")
    right.set_ylim(0, 1.02)
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.set_ylabel("Fraction within a factor of two")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        bbox_to_anchor=(0.04, 0.775),
        loc="lower left",
        ncol=len(names),
        columnspacing=1.0,
    )
    finish(
        fig,
        "horizons",
        "The Monte Carlo comparator uses four exact teacher-forced likelihoods per query. The learned methods use isolated scoring with no subject calls.",
    )


def masks():
    a = read("mask_exposure")
    f = read("nll_by_horizon")
    if f.empty:
        return
    fig, (left, right) = canvas(
        "When is the scoring question actually asked?",
        "Expected direct supervision on the hex law at 32,768 updates and held-out scoring loss across all eight laws.",
        height=5.4,
    )
    fig.subplots_adjust(top=0.75, bottom=0.18)
    for mode, label, c in [
        ("random", "Random subsets", CORAL),
        ("gap", "Contiguous gaps", GOLD),
        ("mixed", "10% forward", PLUM),
        ("balanced", "50% forward", SEA),
        ("scoring", "Scoring only", BLUE),
    ]:
        s = a[(a.dataset == "stoch-a") & (a.law == "hex") & (a["mode"] == mode)]
        d = f[f.run == "s-" + mode + "-1"]
        if not len(d):
            continue
        left.plot(
            s.depth,
            s.visits_at_32768.where(s.visits_at_32768 > 0),
            lw=1.9,
            color=c,
            ms=4,
            marker="o",
            label=label,
        )
        right.plot(d.horizon, d.nll, lw=1.9, color=c, ms=4, marker="o")
    left.set_yscale("log")
    left.axhline(1, ls=":", lw=1, c=MUTED)
    for ax in (left, right):
        ax.set_xticks(range(1, 9))
        ax.set_xlabel("Next token position")
    left.set_ylabel("Expected direct examples, log scale")
    right.set_ylabel("Held-out nats per token")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        bbox_to_anchor=(0.04, 0.775),
        loc="lower left",
        ncol=5,
        columnspacing=1.0,
    )
    finish(
        fig,
        "masks",
        "The gap sampler can match the exact scoring pattern only at position one. Scoring positions can also benefit from indirect training on other masks.",
    )


def oracle():
    a = read("exact_events")
    q = read("events_by_law")
    if not len(q):
        return
    methods = [
        ("alternate_oracle", "GELU-2L weights the prompts", SEA),
        ("independent_oracle", "Reset to the prompt prior", BLUE),
        ("mc-64", "64 prompt draws", GOLD),
        ("mc-1", "One prompt draw", CORAL),
    ]
    fig, (left, right) = canvas(
        "How much does the hidden prompt matter?",
        "Every method here uses true GELU-1L likelihoods. Only the prompt weighting or the number of evaluations changes.",
        height=5.8,
        space=0.33,
    )
    fig.subplots_adjust(top=0.735, bottom=0.188)
    q = q[(q.kind == "natural") & (q.bucket == "all") & (q.horizon == 8)]
    order = q[q.run == "independent_oracle"].sort_values("coverage2").law.tolist()
    y = np.arange(len(order))
    for j, (name, label, c) in enumerate(methods):
        d = a[
            (a.run == name) & (a.kind == "natural") & (a.bucket == "all")
        ].sort_values("horizon")
        left.plot(d.horizon, d.coverage2, marker="o", ms=4, color=c, lw=2, label=label)
        z = q[q.run == name].set_index("law").loc[order]
        right.scatter(
            z.coverage2, y + (1.5 - j) * 0.155, s=31, c=c, edgecolor="white", lw=0.65
        )
    left.set_ylim(-0.025, 1.04)
    left.set_xticks(range(1, 9))
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.set_xlabel("Continuation length")
    left.set_ylabel("Fraction within a factor of two")
    right.grid(False)
    right.grid(axis="x", color=FAINT, lw=0.8)
    right.set_yticks(y, labels=order)
    right.xaxis.set_major_formatter(PercentFormatter(1))
    right.set_xlim(-0.02, 1.02)
    right.set_xlabel("Within a factor of two at length eight")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.06, 0.765),
        ncol=4,
        columnspacing=1.15,
    )
    finish(
        fig,
        "oracle",
        "Each law contributes 128 independent continuations. The two full-support methods integrate 512 prompts at every position.",
    )


def rate_progress():
    exact = read("exact")
    if exact.empty:
        return
    events = read("exact_events")
    actual = events[
        (events.kind == "natural") & (events.horizon == 8) & (events.bucket == "rare")
    ]
    values = exact.merge(actual, on="run", validate="one_to_one")
    groups = [
        (
            "Balanced masks",
            ("s-balanced-replay", "s-balanced-1", "s-balanced-long-1"),
            BLUE,
        ),
        ("Random subsets", ("s-random-1", "s-random-long-1"), CORAL),
        ("Scoring only", ("s-scoring-1", "s-scoring-long-1"), SEA),
        ("Soft targets, frozen basis", ("p-basis-1",), PLUM),
    ]
    paths = []
    for label, names, c in groups:
        f = values[values.run.str.startswith(tuple(x + "-at-" for x in names))]
        if len(f) >= 3:
            paths.append((label, f.sort_values("step").drop_duplicates("step"), c))
    if not paths:
        return
    fig, (a, b) = canvas(
        "Does lower average loss buy accurate rare rates?",
        "The left panel covers every next token. The right panel uses 1,013 previously unseen natural continuations below 10⁻⁸.",
        height=5.6,
    )
    fig.subplots_adjust(top=0.74, bottom=0.19)
    for label, f, c in paths:
        for ax, field in ((a, "integrated_kl"), (b, "coverage2")):
            ax.plot(
                f.step / 1024,
                f[field],
                marker="o",
                markersize=4,
                color=c,
                label=label,
                lw=2,
            )
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        step = max(f.step.max() for _, f, _ in paths) / 1024
        start = min(f.step.min() for _, f, _ in paths) / 1024
        ticks = [2.0**i for i in range(-1, 12) if start <= 2**i <= step]
        ax.set_xticks(ticks, labels=[f"{z:g}" for z in ticks])
        ax.set_xlabel("Updates in units of 1,024")
    a.set_ylim(bottom=0)
    a.set_ylabel("Excess nats per token")
    a.axhline(0.1, color=MUTED, ls="--", lw=1.15)
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_ylim(0, max(0.55, b.get_ylim()[1]))
    b.axhline(0.5, color=MUTED, ls="--", lw=1.15)
    b.set_ylabel("Fraction within a factor of two")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.06, 0.77),
        ncol=len(handles),
        columnspacing=1.15,
    )
    finish(
        fig,
        "progress",
        "Dashed lines mark the two study targets. Each point is a fixed checkpoint. KL averages over the full vocabulary at sampled prefixes.",
    )


def tail():
    f = read("first_rates")
    if f.empty:
        return
    labels = [
        "[-inf,-10)",
        "[-10,-8)",
        "[-8,-7)",
        "[-7,-6)",
        "[-6,-5)",
        "[-5,-4)",
        "[-4,-3)",
        "[-3,0)",
    ]
    display = [
        "<−10",
        "−10 to −8",
        "−8 to −7",
        "−7 to −6",
        "−6 to −5",
        "−5 to −4",
        "−4 to −3",
        "≥−3",
    ]
    which = f[f.band.isin(labels)]
    choices = [
        ("s-balanced-1", "Balanced masks", BLUE),
        ("s-scoring-1", "Scoring only", SEA),
        ("p-on-1", "Soft targets", GOLD),
        ("p-dense-1", "Soft, dense head", CORAL),
        ("p-basis-1", "Soft, frozen basis", PLUM),
    ]
    methods = [x for x in choices if x[0] in set(which.run)]
    if len(methods) < 2:
        return
    labels, display = zip(
        *[(x, y) for x, y in zip(labels, display) if x in set(which.band)]
    )
    fig, (a, b) = canvas(
        "A rare token and a rare group can tell different stories",
        "First position only. Each bin groups law–token pairs by their exact marginal probability.",
        height=6.35,
    )
    fig.subplots_adjust(top=0.765, bottom=0.275)
    for name, label, c in methods:
        row = which[which.run == name].set_index("band").loc[list(labels)]
        for ax, field in ((a, "signed_decades"), (b, "mass_ratio")):
            ys = np.log10(row[field]) if field == "mass_ratio" else row[field]
            ax.plot(
                range(len(row)),
                ys,
                marker="o",
                markersize=4,
                color=c,
                label=label,
                lw=2,
            )
    for ax in (a, b):
        ax.axhline(0, c=MUTED, ls="--", lw=1.1)
        ax.set_xticks(
            range(len(display)), labels=display, rotation=35, ha="right", fontsize=8.6
        )
        ax.set_xlabel("True log₁₀ probability")
    a.set_ylabel("Mean log₁₀ ratio across tokens")
    b.set_ylabel("Log₁₀ ratio of total probability mass")
    handles, leg = a.get_legend_handles_labels()
    fig.legend(
        handles,
        leg,
        loc="lower left",
        bbox_to_anchor=(0.06, 0.79),
        ncol=len(handles),
        columnspacing=1,
    )
    finish(
        fig,
        "tail",
        "A ratio of zero on this log scale is exact. The left panel weights each law–token pair equally. The right compares the two sums within each bin.",
    )


def interventions():
    plans = [
        ("eval-online-a", "online", "Weight attention", BLUE),
        ("eval-live-both", "online-both", "Weights and activations", PLUM),
        ("eval-live-edges", "online-edges", "Learned edge functions", SEA),
    ]
    if not all((DATA / a / "summary.json").is_file() for a, b, c, d in plans):
        return
    fig, axes = canvas(
        "What happens when the subject’s output bias changes?",
        "The frozen estimator receives updated weights. Each dot is a four-symbol outcome from one of 32 unseen subjects.",
        cols=3,
        width=12.4,
        height=5.55,
        space=0.14,
    )
    fig.subplots_adjust(top=0.725, bottom=0.185)
    expected = None
    for i, (folder, key, title, c) in enumerate(plans):
        ax = axes[i]
        with np.load(DATA / folder / "metrics-ground.npz") as f:
            k = f["case"].tolist().index("large")
            keep = f["subject"] >= 96
            truth = f["truth"][:, keep]
        with np.load(DATA / folder / ("metrics-" + key + "-2048.npz")) as f:
            pred = f["pred"][:, keep]
        x = (truth[k] - truth[0]).ravel() / np.log(10)
        y = (pred[k] - pred[0]).ravel() / np.log(10)
        if expected is not None:
            np.testing.assert_allclose(x, expected)
        expected = x
        large = x >= 3
        hit = np.abs(x[large] - y[large]) <= np.log10(2)
        ax.axvspan(3, 7, alpha=0.065, color=CORAL)
        ax.plot([-8, 7], [-8, 7], lw=1.1, c=MUTED, ls="--", zorder=2)
        ax.scatter(x[~large], y[~large], color=c, s=3, alpha=0.16, edgecolors="none")
        ax.scatter(x[large], y[large], color=CORAL, s=9, alpha=0.8, edgecolors="none")
        ax.set_xlim(-8.4, 7.1)
        ax.set_ylim(-8.4, 7.1)
        ax.set_aspect("equal")
        ticks = [-8, -6, -4, -2, 0, 2, 4, 6]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_title(title, pad=11)
        if i == 0:
            ax.set_ylabel("Predicted log₁₀ multiplier")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("True log₁₀ multiplier")
        ax.text(
            0.045,
            0.952,
            f"{hit.sum()} of {large.sum()} within 2×",
            va="top",
            transform=ax.transAxes,
            fontsize=10,
            color=CORAL,
            fontweight="bold",
        )
    finish(
        fig,
        "interventions",
        "Orange dots mark true increases of at least 1,000×. Counts refer to the multiplier. All panels use the same 8,192 outcomes and the same training histories.",
    )


def online_learning():
    t = read("online_matched")
    if t.empty:
        return
    fig, axes = canvas(
        "Can the interpreter keep up with a changing subject?",
        "The learner trains alongside the subject. Both are evaluated at the same update on four-symbol continuations.",
        height=5.95,
        width=11.8,
    )
    fig.subplots_adjust(top=0.72, bottom=0.185)
    rows = [
        ("online-native", "Activations", GOLD),
        ("online", "Weights", BLUE),
        ("online-both", "Both", PLUM),
        ("online-edges", "Learned edge functions", SEA),
    ]
    for ax, group, title in zip(
        axes,
        ("seen", "novel"),
        ("64 subjects in training", "32 subjects with new training rules"),
    ):
        for name, label, c in rows:
            sub = t[
                (t.group == group)
                & (t.step >= 8)
                & (t.run == name + "-" + t.step.astype(str))
            ].sort_values("step")
            if sub.empty:
                continue
            ax.plot(
                sub.step,
                sub.kl,
                color=c,
                lw=2.1,
                marker="o",
                markersize=4.2,
                label=label,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 2)
        ax.set_yticks(
            [0.0001, 0.001, 0.01, 0.1, 1],
            labels=["0.0001", "0.001", "0.01", "0.1", "1"],
        )
        ax.set_title(title, loc="left")
        ax.set_xticks(
            [8, 32, 128, 512, 2048], labels=["8", "32", "128", "512", "2,048"]
        )
        ax.set_xlabel("Subject and interpreter updates")
    axes[0].set_ylabel("Exact KL per symbol (nats)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.07, 0.767), ncol=4)
    finish(
        fig,
        "online",
        "One cohort. Lower is better. The weight readers see the current subject at inference. The activations-only model receives no subject evidence at scoring.",
    )


def matched_rates():
    z = read("matched_probability")
    if z.empty:
        return
    z = z[(z.threshold == 0.1)].set_index("run")
    choices = [
        ("s-random-1", "Random subsets"),
        ("s-balanced-1", "Balanced"),
        ("s-scoring-1", "Scoring only"),
        ("s-balanced-long-1", "Balanced, longer"),
        ("c-on-1", "One step"),
        ("p-on-1", "Soft targets"),
        ("p-dense-1", "Soft, dense"),
        ("p-basis-1", "Soft, frozen basis"),
    ]
    choices = [(a, b) for a, b in choices if a in z.index]
    if not choices:
        return
    f = z.loc[[k for k, _ in choices]]
    n = int(f.n.iloc[0])
    fig, (ax,) = canvas(
        "Even pairs with similar rates can have different errors",
        f"{n} pairs of natural and scrambled strings matched within each law to 0.1 log₁₀ units, without reuse.",
        cols=1,
        width=10.1,
        height=3.25 + 0.39 * len(f),
    )
    fig.subplots_adjust(
        left=0.216,
        bottom=0.95 / fig.get_figheight(),
        top=1 - 1.43 / fig.get_figheight(),
    )
    ix = np.arange(len(f))[::-1]
    ax.axvline(0, c=MUTED, lw=1, ls="--")
    ax.hlines(ix, f.natural, f.scrambled, color=FAINT, lw=5, zorder=2)
    for field, label, c in (
        ("natural", "Natural", BLUE),
        ("scrambled", "Scrambled", CORAL),
    ):
        ax.scatter(f[field], ix, c=c, label=label, s=55, zorder=3)
    ax.set_yticks(ix, labels=[b for k, b in choices])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=FAINT, lw=0.7)
    ax.set_ylim(-0.45, len(f) - 0.55)
    ax.set_xlabel("Average log₁₀ (predicted / true rate)")
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(-0.018, 1), borderaxespad=0.2)
    finish(
        fig,
        "matched",
        "Negative values mean underprediction. The overlap is concentrated in the hex law. This matching analysis was added after seeing the first results.",
    )


def main():
    interventions()
    online_learning()
    matched_rates()
    training()
    horizons()
    masks()
    oracle()
    rate_progress()
    tail()


if __name__ == "__main__":
    main()
