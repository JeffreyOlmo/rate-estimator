"""Exact finite checks for the residual certificate in bidirectional_arc.md."""

from fractions import Fraction as F
from itertools import product


def normalize(weights):
    return {x: F(w, sum(weights.values())) for x, w in weights.items()}


def prefix_mass(table, prefix):
    return sum(v for x, v in table.items() if x[: len(prefix)] == prefix)


def check(d, b, h, f):
    """Compute both sides independently, including predictable and centered terms."""
    points = list(d)
    n = len(points[0])
    a = {x: d[x] * h[x] for x in points}
    p = sum(a.values())
    residual = {x: a[x] / b[x] - f[()] for x in points}
    risk = sum(b[x] * residual[x] ** 2 for x in points)
    var = sum((a[x] - p * b[x]) ** 2 / b[x] for x in points)
    assert risk == (p - f[()]) ** 2 + var
    if p:
        assert var == p**2 * sum((a[x] / p - b[x]) ** 2 / b[x] for x in points)
    # The unnormalized residual attains the dual supremum by homogeneity.
    test_error = sum((a[x] - f[()] * b[x]) * residual[x] for x in points)
    assert test_error**2 == risk * sum(b[x] * residual[x] ** 2 for x in points)
    center = {x: F(0) for x in points}
    bias = {x: F(0) for x in points}
    noise_energy = F(0)
    z = {s: prefix_mass(d, s) * v / prefix_mass(b, s) for s, v in f.items()}
    z.update({x: a[x] / b[x] for x in points})
    for depth in range(n):
        for s in product((0, 1), repeat=depth):
            children = [s + (i,) for i in [0, 1]]
            mass = prefix_mass(b, s)
            mean = sum(prefix_mass(b, u) * z[u] for u in children) / mass
            noise_energy += sum(
                prefix_mass(b, u) * (z[u] - mean) ** 2 for u in children
            )
            for x in points:
                if x[:depth] == s:
                    bias[x] += mean - z[s]
                    center[x] += z[x[: depth + 1]] - mean
    assert all(bias[x] + center[x] == residual[x] for x in points)
    assert sum(b[x] * center[x] for x in points) == 0
    assert sum(b[x] * center[x] ** 2 for x in points) == noise_energy
    assert sum(b[x] * bias[x] for x in points) == p - f[()]
    # Verify the sharp direction bound via an arbitrary signed local score.
    if p:
        g = {x: F(i**2 - 7, 5) for i, x in enumerate(points)}
        mean = sum(b[x] * g[x] for x in points)
        gap = sum(a[x] * g[x] for x in points) / p - mean
        assert (p * gap) ** 2 <= risk * sum(b[x] * (g[x] - mean) ** 2 for x in points)
        # Finite tilt at fixed inputs, including exact zeros and ones.
        for odds in (F(1, 7), F(1), F(5)):
            w = {x: odds / (1 + (odds - 1) * h[x]) for x in points}
            optimum = sum(d[x] * h[x] * w[x] for x in points)
            forecast = f[()] * sum(b[x] * w[x] for x in points)
            assert (optimum - forecast) ** 2 <= risk * sum(
                b[x] * w[x] ** 2 for x in points
            )


def main():
    points = list(product((0, 1), repeat=3))
    d = normalize(dict(zip(points, [1, 2, 7, 1, 5, 1, 1, 4], strict=True)))
    proposals = [d, normalize(dict(zip(points, [3, 1, 5, 1, 2, 2, 7, 6], strict=True)))]
    f = {
        s: F(i + 1, 10)
        for i, s in enumerate(s for n in range(3) for s in product((0, 1), repeat=n))
    }
    count = 0
    for b in proposals:
        for values in product((F(0), F(1)), repeat=len(points)):
            h = dict(zip(points, values, strict=True))
            check(d, b, h, f)
            count += 1
        h = {x: F(i + 1, 10) for i, x in enumerate(points)}
        check(d, b, h, f)
        count += 1
    print(f"Verified {count} exact rational cases.")


if __name__ == "__main__":
    main()
