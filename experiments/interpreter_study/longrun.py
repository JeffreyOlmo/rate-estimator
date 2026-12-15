"""Test extrapolation over held-forward checkpoints, separately from rare-rate accuracy."""

import math
import pandas as pd
import numpy as np
from .analysis import TABLES, table
from .forecast import lock


def project(params, origin, step):
    return params["floor"] + params["scale"] * (step / origin) ** (-params["exponent"])


def crossing(params, origin, target):
    """Use log-time to distinguish unreachable targets from remote finite fits."""
    a, b, p = params["floor"], params["scale"], params["exponent"]
    if a + b <= target:
        return dict(state="already", step=origin, log10_updates=math.log10(origin))
    if a >= target:
        return dict(state="unreachable")
    x = math.log10(origin) + math.log10(b / (target - a)) / p
    return dict(state="extrapolated", log10_updates=x, step=10**x if x < 200 else None)


def profile():
    if not (TABLES / "conditional_reference.csv").exists():
        return
    ref = pd.read_csv(TABLES / "conditional_reference.csv")
    row = ref[(ref.field == "entropy") & (ref.horizon == 8)].iloc[0]
    floor = row.value
    target = floor + 0.1
    ar = pd.read_csv(TABLES / "arithmetic.csv").set_index("run")
    curves = pd.read_csv(TABLES / "curves.csv")
    forecasts = pd.read_csv(TABLES / "forecasts.csv")
    records = []
    # These sensitivity fits are post hoc. Only the zero-asymptote bound was
    # locked in the GELU procedure before observing new development curves.
    for name in (
        "s-balanced-1",
        "s-balanced-long-1",
        "c-on-long-1",
        "s-balanced-2",
        "s-balanced-3",
        "p-on-1",
        "p-basis-1",
        "p-basis-extra-1",
        "p-dense-1",
        "s-n131072",
        "s-w128",
        "s-depth4",
        "s-random-long-1",
        "s-scoring-long-1",
        "c-deep-1",
        "p-deep-1",
        "c-many-1",
        "p-many-1",
        "p-pile-deep-1",
        "p-other-deep-1",
    ):
        d = curves[curves.run == name]
        if d.empty:
            continue
        end = d.step.max()
        budget = ar.loc[name, "equivalent_steps"]
        for origin in [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]:
            if origin > end or not (d.step == origin).any():
                continue
            for mode, start, f in [
                ("full", 512, 0.0),
                ("floor", 512, floor),
                ("recent", max(512, origin // 4), 0.0),
                ("recent_floor", max(512, origin // 4), floor),
            ]:
                history = d[(d.step >= start) & (d.step <= origin)][["step", "nll"]]
                if len(history) < 4:
                    continue
                fit = lock(history.to_dict("records"), origin, floor=f)
                last = history.nll.iloc[-1]
                endpoint = project(fit, origin, end)
                b = project(fit, origin, budget)
                records.append(
                    dict(
                        run=name,
                        mode=mode,
                        start=start,
                        origin=origin,
                        endpoint=end,
                        nll=last,
                        observations=len(history),
                        true_endpoint=d.nll.iloc[-1],
                        forecast_endpoint=endpoint,
                        endpoint_error=endpoint - d.nll.iloc[-1],
                        rmse=fit["training_rmse"],
                        floor=fit["floor"],
                        scale=fit["scale"],
                        exponent=fit["exponent"],
                        information_floor=floor,
                        fixed_se=row.fixed_se,
                        threshold=target,
                        parity_updates=budget,
                        observed_fraction=origin / budget,
                        forecast_at_parity=b,
                        violates_floor=b < floor,
                        **crossing(fit, origin, target),
                    )
                )
    table("loss_scenarios", records)
    # Aggregate calibration by actual held-forward factor. Keep the longest
    # continuation of each experimental trajectory.
    test = forecasts[forecasts.actual.notna()].copy()
    test = test[test.run != "s-balanced-replay"]
    links = pd.read_csv(TABLES / "fits.csv")
    if "resume" in links.columns:
        parents = links[links.run.isin(test.run)].resume.dropna()
        test = test[~test.run.isin(parents)]
    test["ratio"] = test.horizon / test.origin
    quality = []
    for (stage, origin, ratio), d in test.groupby(["stage", "origin", "ratio"]):
        for name in ("power", "flat", "loglinear"):
            e = d[name + "_error"]
            quality.append(
                dict(
                    stage=stage,
                    origin=origin,
                    ratio=ratio,
                    method=name,
                    n=len(d),
                    mae=e.abs().mean(),
                    median=e.abs().median(),
                    max=e.abs().max(),
                    bias=e.mean(),
                    rmse=np.mean(e**2) ** 0.5,
                )
            )
    table("held_forward", quality)


if __name__ == "__main__":
    profile()
