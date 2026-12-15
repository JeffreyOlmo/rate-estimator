"""Forecasts use only observations at or before the stated origin."""

import math
import numpy as np


def lock(history, origin, key="nll", floor=0.0):
    data = [(r["step"], r[key]) for r in history if 512 <= r["step"] <= origin]
    t, y = np.array(data, dtype=float).T
    if len(y) < 4 or t[-1] != origin:
        raise ValueError("Missing observations at origin")
    assert np.isfinite(y).all()
    z = t / origin
    best = (math.inf,)
    for exp in np.arange(0.01, 2.001, 0.005):
        x = z ** (-exp)
        b = max(0.0, ((x - x.mean()) @ (y - y.mean())) / np.sum((x - x.mean()) ** 2))
        a = float(y.mean() - b * x.mean())
        if a < floor:
            a = floor
            b = max(0.0, x @ (y - floor) / (x @ x))
        mse = np.mean((a + b * x - y) ** 2)
        if mse < best[0]:
            best = tuple(map(float, (mse, a, b, exp)))
    mse, a, b, p = best
    slope, intercept = np.polyfit(np.log(z), y, 1)
    pred = {}
    for factor in (1.5, 2, 3, 4, 6, 8, 16, 32, 64, 128):
        pred[str(int(origin * factor))] = dict(
            power=a + b * factor ** (-p),
            loglinear=max(floor, float(intercept + slope * math.log(factor))),
            flat=float(y[-1]),
        )
    return dict(
        field=key,
        origin=origin,
        observations=len(data),
        floor=a,
        scale=b,
        exponent=p,
        training_rmse=mse**0.5,
        forecast=pred,
    )
