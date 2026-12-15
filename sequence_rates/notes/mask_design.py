"""Reference two-gap sampler for optimal_masking.md. Uses no tokens or model data.

Mask intervals are zero-based, half-open, and local to their segment. The
returned CE weights index the concatenated prompt and continuation. Build
one schedule per law length. This script does not change the ARC trainer.
"""

from bisect import bisect_right
from itertools import accumulate
from math import fsum, isclose, isfinite, log
from random import Random


def intervals(length):
    return [(length, length)] + [
        (i, j) for i in range(length) for j in range(i + 1, length + 1)
    ]


def probabilities(values, count):
    values = [1.] * count if values is None else list(values)
    if len(values) != count or any(not isfinite(x) or x < 0 for x in values):
        raise ValueError('Expected a finite nonnegative weight for each position')
    total = fsum(values)
    if total <= 0:
        raise ValueError('At least one weight must be positive')
    return [x / total for x in values]


class Schedule:
    """Maximize the weaker of backward and general coverage at a forward floor.

    forward_steps[j] weights the next output after j visible outputs.
    posterior_lengths[r-1] weights the input chain after r visible outputs.
    weighted=False preserves equal CE weight for every hidden token.
    """

    def __init__(self, n, m, *, floor=0.5, weighted=False,
                 forward_steps=None, posterior_lengths=None):
        if n < 1 or m < 1 or not 0 <= floor < 1:
            raise ValueError('Use positive lengths and a floor in [0, 1)')
        self.n, self.m = n, m
        self.floor, self.weighted = floor, weighted
        self.xg, self.yg = intervals(n), intervals(m)
        self.count = len(self.xg) * len(self.yg) - 1
        fp = probabilities(forward_steps, m)
        bp = probabilities(posterior_lengths, m)
        self.forward = {((0, n), (j, m)): p for j, p in enumerate(fp) if p}
        self.backward = {((i, n), (j, m)): p / n
                         for j, p in enumerate(bp, 1) if p for i in range(n)}
        self.special = tuple(sorted(self.forward.keys() | self.backward.keys()))
        self.other_count = self.count - len(self.special)
        # For each special mask its only deployment targets are Y[j] and X[i].
        self.zf = 1. if weighted else fsum(
            self.size(g) * f for g, f in self.forward.items())
        self.zb = 1. if weighted else fsum(
            self.size(g) * b for g, b in self.backward.items())
        self._parts = {g: (self.size(g), self.forward.get(g, 0.) / self.zf,
                           self.backward.get(g, 0.) / self.zb) for g in self.special}
        lo, hi = 0., 1.
        for _ in range(55):
            mid = (lo + hi) / 2
            if self.required_mass(mid) <= 1:
                lo = mid
            else:
                hi = mid
        self.coverage = lo
        self._cdf = list(accumulate(self.prob(g) for g in self.special))

    @staticmethod
    def size(mask):
        (i, k), (j, l) = mask
        return k - i + l - j

    def _mass(self, parts, gamma):
        size, f, b = parts
        base = gamma / self.count
        if not self.weighted:
            return max(self.floor * size * f, gamma * size * b, base)
        a = base / size
        return base + max(0., self.floor*f - a) + max(0., gamma*b - a)

    def required_mass(self, gamma):
        return (self.other_count * gamma / self.count
                + fsum(self._mass(v, gamma) for v in self._parts.values()))

    def prob(self, mask):
        """Probability of any legal mask using the canonical empty intervals."""
        if mask in self._parts:
            return self._mass(self._parts[mask], self.coverage)
        return self.coverage / self.count

    def weights(self, mask):
        """Unit-sum CE coefficients for every hidden token of a legal mask."""
        (i, k), (j, l) = mask
        positions = [*range(i, k), *range(self.n+j, self.n+l)]
        if not self.weighted or mask not in self._parts:
            return dict.fromkeys(positions, 1 / len(positions))
        g, f, b = self._parts[mask]
        base = self.coverage / (self.count * g)
        w = dict.fromkeys(positions, base)
        if f:
            w[self.n + j] = max(base, self.floor * f)
        if b:
            w[i] = max(base, self.coverage * b)
        p = self.prob(mask)
        return {t: v / p for t, v in w.items()}

    def draw(self, rng):
        """Use a mask RNG independent of the trajectory and of hidden values."""
        index = bisect_right(self._cdf, rng.random())
        if index < len(self.special):
            mask = self.special[index]
        else:
            # Ordinary masks all have the same mass. Rejection is over shapes.
            while True:
                mask = rng.choice(self.xg), rng.choice(self.yg)
                if self.size(mask) and mask not in self._parts:
                    break
        return mask, self.weights(mask)


def check(s):
    assert isclose(s.required_mass(s.coverage), 1., abs_tol=1e-12)
    assert s.required_mass(s.coverage + 1e-7) > 1
    for g in s.special:
        (i, _), (j, _) = g
        p, w = s.prob(g), s.weights(g)
        assert isclose(fsum(w.values()), 1., abs_tol=1e-12)
        assert len(w) == s.size(g)
        assert min(w.values()) * p + 1e-15 >= s.coverage / (s.count * s.size(g))
        if g in s.forward:
            assert p * w[s.n+j] + 1e-15 >= s.floor * s.forward[g] / s.zf
        if g in s.backward:
            assert p * w[i] + 1e-15 >= s.coverage * s.backward[g] / s.zb
    rng = Random(7)
    for _ in range(100):
        g, w = s.draw(rng)
        assert s.size(g) > 0 and isclose(fsum(w.values()), 1.)


def binomials(n, p):
    """Binomial probability vectors for 0 through n independent draws."""
    a = [1.]
    yield a
    for _ in range(n):
        a = [(1-p)*x + p*y for x, y in zip(a + [0.], [0.] + a)]
        yield a


def log_errors(n, p, reach):
    """First and second moments of log((hits+.5)/(visits+1)) - log(p)."""
    logs = [log(k + .5) for k in range(n+1)]
    conditional = []
    for c, weights in enumerate(binomials(n, p)):
        base = log(p*(c+1))
        errors = [logs[k]-base for k in range(c+1)]
        conditional.append((fsum(w*e for w, e in zip(weights, errors)),
                            fsum(w*e*e for w, e in zip(weights, errors))))
    if reach == 1.:
        return conditional
    return [(fsum(w*conditional[c][0] for c, w in enumerate(weights)),
             fsum(w*conditional[c][1] for c, w in enumerate(weights)))
            for weights in binomials(n, reach)]


def finite_example(n=1000):
    first = log_errors(n, .1, 1.)
    second = log_errors(n, .1, .1)

    def risk(k):
        a, aa = first[n-k]
        b, bb = second[k]
        return aa + bb + 2*a*b

    best = min(range(1, n), key=risk)
    for k in (round(3*n/7), round(n/2), round(n/(1+10**-.5)), best):
        print(f'{k:4d} / {n} second-step draws, expected squared log error {risk(k):.6f}')
    return best


if __name__ == '__main__':
    # Synthetic lengths include the 32-by-32 example and the eight ARC lengths.
    for n, m in [(1, 1), (2, 3), (4, 4), (32, 32)] + [
            (n, 32) for n in (33, 33, 34, 34, 21, 26, 25, 30)]:
        for weighted in (False, True):
            s = Schedule(n, m, weighted=weighted)
            check(s)
            f = fsum(s.prob(g) for g in s.forward)
            b = fsum(s.prob(g) for g in s.backward if g not in s.forward)
            print(f'{n:2d} x {m:2d} weighted={weighted!s:5} gamma={s.coverage:.7f}'
                  f' forward masks={f:.4%} backward-only masks={b:.4%} other={1-f-b:.4%}')
            # Also exercise nonuniform depth priorities and singleton horizons.
            check(Schedule(n, m, floor=.7, weighted=weighted,
                           forward_steps=range(m, 0, -1), posterior_lengths=[1]+[0]*(m-1)))
    optimum = finite_example()
    assert optimum == 773
