"""Finite checks for bidirectional_math.md. Run with Python 3, no model required."""

from fractions import Fraction as F
from itertools import product
from math import ceil, prod, sqrt


def words(n):
    return list(product((0, 1), repeat=n))


def check_shared_predicate():
    a, b = F(1, 10), F(12, 100)
    n = 6000
    assert b**12 > 4 * a**12
    lower = ceil(F(9, 10) / (b**12 - a**12))
    assert lower == 113_692_342_068
    error = (sqrt(a*b) + sqrt((1-a)*(1-b)))**n
    assert error < .05 and n * b**12 < 5.35e-8
    # Group the last eleven predicate values into their conjunction.
    for p in (a, b):
        joint = {(u, y, z): F(0) for u, y, z in words(3)}
        for u, first, rest in words(3):
            mass = (p if first else 1-p) * (p**11 if rest else 1-p**11) / 2
            joint[u, first*rest, u ^ first] += mass
        for z in (0, 1):
            assert sum(joint[u, 1, z] for u in (0, 1)) == p**12 / 2
            assert sum(joint[1-z, y, z] for y in (0, 1)) == p / 2
    print(f'output-only lower bound = {lower:,}, masked error bound = {error:.8f}')


def check_affine_masks():
    # All two-output linear maps on three bits, for every allowed mask.
    def gaps(n):
        return [()] + [tuple(range(i, j)) for i in range(n) for j in range(i+1, n+1)]

    cases = 0
    for a, b in product(range(8), repeat=2):
        rows = [1, 2, 4, a, b]
        data = [tuple((x & v).bit_count() % 2 for v in rows) for x in range(8)]
        for left, right in product(gaps(3), gaps(2)):
            hidden = set(left) | {3+i for i in right}
            if not hidden:
                continue
            visible = sorted(set(range(5)) - hidden)
            span = {0}
            for i in visible:
                span |= {v ^ rows[i] for v in span}
            groups = {}
            for execution in data:
                groups.setdefault(tuple(execution[i] for i in visible), []).append(execution)
            for group in groups.values():
                for i in hidden:
                    ones = sum(execution[i] for execution in group)
                    if rows[i] in span:
                        assert ones in (0, len(group))
                    else:
                        assert 2*ones == len(group)
            cases += 1
    print(f'{cases} affine subject and mask combinations passed')


def check_masks():
    n = m = 32
    count = (1 + n * (n + 1) // 2) * (1 + m * (m + 1) // 2) - 1
    sizes = list(range(n + m, 0, -1))
    budget = [F(g, 2 * sum(sizes)) for g in sizes]
    assert {g / p for g, p in zip(sizes, budget)} == {4160}
    assert count * max(sizes) == 17_909_760
    for name, path in [('forward', sizes[:m]), ('backward', sizes[m:])]:
        mass = sum(F(1, count * g) for g in path)
        print(f'{name} loss weight per million = {float(mass) * 1e6:.6f}')


def check_paths():
    # Deliberately inconsistent conditionals at the 3 by 2 prefix grid.
    def q(side, x, y, bit):
        p = F(1 + (sum(x) + 3 * sum(y) + len(x) + 2 * len(y) + side) % 6, 7)
        return p if bit else 1 - p

    def edge(side, x, y, i, j):
        return q(side, x[:i], y[:j], (x[i] if side == 0 else y[j]))

    scores = {}
    for x, y in product(words(3), words(2)):
        a = prod(edge(0, x, y, i, 0) for i in range(3))
        b = prod(edge(1, x, y, 3, j) for j in range(2))
        c = prod(edge(1, x, y, 0, j) for j in range(2))
        d = prod(edge(0, x, y, i, 2) for i in range(3))
        squares = prod(
            edge(1, x, y, i, j) * edge(0, x, y, i, j+1)
            / (edge(0, x, y, i, j) * edge(1, x, y, i+1, j))
            for i, j in product(range(3), range(2))
        )
        assert c * d == a * b * squares
        scores[x, y] = c, d

    # Use a deterministic subject with two prompts per continuation.
    truth = {x: (x[0] ^ x[2], x[1]) for x in words(3)}
    for y in words(2):
        winners = [x for x in words(3) if truth[x] == y]
        p = F(len(winners), 8)
        qf = scores[winners[0], y][0]
        hit = sum(scores[x, y][1] for x in winners)
        ratios = [qf * scores[x, y][1] * 8 for x in winners]
        assert qf * hit / p == sum(ratios) / len(ratios)
        second = sum(F(1, len(winners)**2) / scores[x, y][1] for x in winners)
        a, b = min(ratios), max(ratios)
        assert 1 / hit <= second <= (a+b)**2 / (4*a*b*hit)
    print('32 path products and 4 posterior checks passed')


def check_variance():
    # All 256 deterministic binary events on three inputs, including empty.
    leaves = words(3)
    nodes = [s for k in range(3) for s in words(k)]
    children = {s: [s+(a,) for a in (0, 1)] for s in nodes}
    count = 0
    for use_prior in (True, False):
        D, Q = {(): F(1)}, {(): F(1)}
        for s in nodes:
            left, right = children[s]
            d = F(1 + len(s), 5)
            q = d if use_prior else F(1 + sum(s), 4)
            D[left], D[right] = D[s] * (1-d), D[s] * d
            Q[left], Q[right] = Q[s] * (1-q), Q[s] * q
        w = {s: D[s] / Q[s] for s in D}
        for values in words(len(leaves)):
            h = dict(zip(leaves, values))
            for s in reversed(nodes):
                h[s] = sum(D[t] / D[s] * h[t] for t in children[s])
            for f in (dict.fromkeys(D, F(0)), h,
                      {s: F(1 + sum(s) + len(s), 8) for s in D}):
                corrections, variance = {}, F(0)
                for s in nodes:
                    avg = sum(D[t] / D[s] * f[t] for t in children[s])
                    mu = h[s] - avg
                    for t in children[s]:
                        corrections[t] = w[t]*f[t] - w[s]*avg
                        diff = w[t]/w[s] * (h[t]-f[t]) - mu
                        variance += Q[t] * w[s]**2 * diff**2
                z = {x: w[x]*h[x] - sum(corrections[x[:i]] for i in range(1, 4))
                     for x in leaves}
                assert sum(Q[x]*z[x] for x in leaves) == h[()]
                assert sum(Q[x]*(z[x]-h[()])**2 for x in leaves) == variance
                if f is h:
                    assert variance == 0
                count += 1
    print(f'{count} exact mean and variance checks passed')


def check_copy():
    # Group outcomes by the first one. All subsequent corrections are zero.
    p = F(1, 2**32)
    for name, early, scale in (
        ('ordinary', F(1, 2), 0),
        ('backward', F(99, 100), 0),
        ('forward corrections', F(1, 2), 1),
        ('combined', F(99, 100), 1),
        ('combined with 1% scale error', F(99, 100), F(99, 100)),
    ):
        survival, weight, z = F(1), F(1), F(0)
        outcomes = []
        for i in range(1, 33):
            q = early if i <= 16 else F(1, 2)
            f_zero = F(0) if i <= 16 else F(scale, 2**(32-i))
            z += weight * f_zero / 2
            outcomes.append((survival * (1-q), z))
            weight /= 2*q
            survival *= q
            z -= weight * f_zero
        outcomes.append((survival, z + weight))
        assert sum(prob * val for prob, val in outcomes) == p
        relative = sum(prob * (val-p)**2 for prob, val in outcomes) / p**2
        assert relative == early**-16 * (1 + (1-scale)**2 * (2**16-1)) - 1
        print(f'{name} relative variance = {float(relative):.8g}')


if __name__ == '__main__':
    check_shared_predicate()
    check_affine_masks()
    check_masks()
    check_paths()
    check_variance()
    check_copy()
