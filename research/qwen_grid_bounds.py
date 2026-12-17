"""Read-only constants for docs/qwen_grid_bounds.md. Run at the repository root.

python -m research.qwen_grid_bounds
No evaluation labels or trained subject checkpoint are used.
"""

import json
from math import cosh, exp, expm1, log, log1p, sqrt
from pathlib import Path
import torch

from experiments.checkpoint_grid.directional import draw_spans, hidden_draws
from experiments.checkpoint_grid.qwen_grid import load_frame

RUN = Path("artifacts/checkpoint_grid_qwen_ortho_1216a")
FRAME = Path("artifacts/checkpoint_grid_qwen_frame_1216")


def read(name):
    return torch.load(RUN / name, map_location="cpu", mmap=True, weights_only=True)


def log_normalizer(bound, state_radius, gram, vocab):
    return log1p(gram * state_radius**2 / vocab * (expm1(bound) - bound) / bound**2)


def gain_history(w, mean, wc_norm, gram, history, eta):
    """Enclose effective RMS gains using the recorded teacher states, no clip logs."""
    vocab, d = w.shape
    text = history["text"][1:]
    hidden = history["features"][1:, :, 512 : 512 + d].double()
    target = w[text[:, 1:].long()].double() - mean
    assert hidden.shape == target.shape
    # W^T(p-one/V) = W_center^T p. The tiny mean cancels in the gradient.
    outer = torch.zeros(d, dtype=torch.float64)
    for states, labels in zip(hidden, target):
        norm = float(states.norm(dim=-1).max())
        b = wc_norm * norm
        prob_term = gram * norm * expm1(b) / (vocab * b)
        numerator = (states * labels).mean(0).abs() + states.abs().mean(0) * prob_term
        assert outer.max() < 1
        outer += eta * numerator / (1 - outer)
    return outer


def masks(args):
    t, n, length = args["rows"], args["updates"], 5
    gen = torch.Generator().manual_seed(args["seed"] + 1)
    raw = draw_spans((n + 1) * t, length, gen)
    m = raw.reshape(n + 1, t, 2, length)[:n, -1]
    hidden = hidden_draws(m)
    pos = torch.arange(length)
    print("Hidden target counts", hidden.sum(0).tolist())
    print(
        "Intact input prefixes",
        [int((hidden[:, j] & ~m[:, 0, : j + 1].any(1)).sum()) for j in range(length)],
    )
    print(
        "Same local masks as evaluation",
        [
            int((m == torch.stack([pos > j, pos >= j])).all((1, 2)).sum())
            for j in range(length)
        ],
    )
    return int(hidden[:, -1].sum())


def correction(w, mean, b, gram, number, args):
    # Average of the two normalized states also has mean zero and norm <= sqrt(width).
    sd = read("cumulative_history.pt")["state"]
    weight = sd["readout.1.weight"].double()
    bias = sd["readout.1.bias"].double() + weight @ sd["readout.0.bias"].double()
    op = weight * sd["readout.0.weight"].double()[None, :]
    op -= op.mean(1, keepdim=True)
    width = args["width"]
    assert op.shape == (1024, width)
    rad = bias.norm().item() + sqrt(width) * torch.linalg.matrix_norm(op, ord=2).item()
    max_logit = 0.0
    for chunk in w.split(4096):
        z = chunk.double() - mean
        u = z @ op
        max_logit = max(
            max_logit, float(((z @ bias).abs() + sqrt(width) * u.norm(dim=1)).max())
        )
    norm = log_normalizer(b + max_logit, 32 + rad, gram, number)
    print(
        "Estimator correction norm ceiling, max centered logit shift, log normalizer ceiling",
        rad,
        max_logit,
        norm,
    )
    return max_logit, norm, rad


def main():
    torch.set_num_threads(4)
    config = json.loads((RUN / "config.json").read_text())
    args, s = config["args"], config["subject"]
    assert args["random_init"] and args["frozen_head"] and args["initial_query_only"]
    assert (args["rows"], args["updates"], s["lr"]) == (129, 512, 0.005)
    hist = read("history.pt")
    assert hist["steps"] == 128 and hist["equality_checks"] == 129
    if "gain" in hist:
        assert hist["gain"] == 1.0
    w = load_frame(FRAME)
    v, d = w.shape
    # Use the checked Frobenius error as an upper bound on the eigenvalue error.
    info = json.loads((FRAME / "frame.json").read_text())
    gram = 1.0 + info["gram_frobenius"]
    mean = sum(chunk.double().sum(0) for chunk in w.split(4096)) / v
    rows = torch.cat([(chunk.double() - mean).norm(dim=1) for chunk in w.split(4096)])
    print(
        "V, d, min/mean/max centered row norm",
        v,
        d,
        *[float(z) for z in (rows.min(), rows.mean(), rows.max())],
    )
    g = gain_history(w, mean, float(rows.max()), gram, hist, s["lr"])
    print("RMS gain maximum absolute deviation (history)", float(g.max()))
    m = sqrt(d) * max(
        float(((chunk.double() - mean) * (1 + g)).norm(dim=1).max())
        for chunk in w.split(4096)
    )
    c = log_normalizer(m, sqrt(d) * (1 + float(g.max())), gram, v)
    print(
        "Subject M, c, lower and upper probabilities", m, c, exp(-m - c) / v, exp(m) / v
    )
    print(
        "Subject contrast, minimax multiplier, uniform for five",
        exp(2 * m + c),
        exp(m + c / 2),
        v ** (-5),
    )
    print(
        "Fixed string uniform lower/upper at five",
        exp(-5 * (m + c)) / v**5,
        exp(5 * m) / v**5,
    )
    b = sqrt(d) * float(rows.max())
    shift, chat, rad = correction(w, mean, b, gram, v, args)
    print(
        "Learned estimator worst-case per step, five steps and factor",
        m + b + shift + max(c, chat),
        5 * (m + b + shift + max(c, chat)),
        exp(5 * (m + b + shift + max(c, chat))),
    )
    n = masks(args)
    # Both numbers satisfy exp(t)-1 <= k*t (k=2, .5 respectively).
    upper, lower = 1.25643, -1.59362
    assert expm1(upper) <= 2 * upper and expm1(lower) <= lower / 2
    for name, a, delta in [
        ("measured constants", m, c),
        ("rounded outward", 2.262, 0.0052),
    ]:
        ratio = exp(2 * a + delta)
        z = n / (ratio - 1)
        print(
            name,
            "contrast, upper/lower tail, total",
            ratio,
            exp(-upper * z),
            exp(lower * z / 2),
            exp(-upper * z) + exp(lower * z / 2),
        )
    print(
        "Max row RMS multiplier",
        sqrt(1 + v * float(rows.max()) ** 2 / (2 - gram - v * float(mean @ mean))),
    )
    zmax = max(m, b + shift)
    normmax = max(32 + rad, sqrt(d) * (1 + float(g.max())))
    grad = gram * normmax * expm1(zmax) / (v * zmax)
    print(
        "Normalizer gradient, Lipschitz, five-step equal radius",
        grad,
        float(rows.max()) + grad,
        log(2) / (5 * (float(rows.max()) + grad)),
    )
    print("Log-rate / L2 bound for one token", cosh(max(zmax + chat / 2, m + c / 2)))
    print("Correction factor relative to initialization", exp(5 * (shift + grad * rad)))
    print("Fraction of the rate from a set of mass 1e-9, upper bounds")
    for length in range(1, 6):
        high = 1e-9 * exp((2 * 2.262 + 0.0052) * length)
        print(length, high / (1 - 1e-9 + high))
    assert m < 2.262 and c < 0.0052 and zmax < 2.333 and chat < 0.008
    assert grad < 0.00063 and float(rows.max()) < 0.07063 and n == 439
    assert g.max() < 0.000492 and rad < 6.975 and shift < 0.07179
    assert exp(5 * (shift + grad * rad)) < 1.47
    assert exp(-1.25643 * z) + exp(-0.79681 * z) < 0.0245
    assert 5 * (0.07063 + 0.00063) * 1.94 < log(2)
    assert 0.65 + 5 * 0.008 < log(2)


if __name__ == "__main__":
    main()
