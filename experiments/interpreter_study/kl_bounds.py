"""Distribution-free rare-rate coverage from a complete-sequence log loss."""

import math
from .analysis import table


def required(bad, factor=2.0):
    """Sharp infimum over finite laws with at least bad mass outside a factor."""
    if not 0 <= bad <= 1 or factor <= 1:
        raise ValueError((bad, factor))
    high = factor
    low = 1 / factor
    slope = math.log(factor)
    if bad == 0:
        return 0.0
    if bad == 1:
        return (factor - 1) / (factor + 1) * slope
    flat = (high - low) / (2 * slope)
    a = min(bad, (flat * (1 - bad) - 1 + bad * high) / (high - low))
    # Avoid subtracting nearly equal quantities for either limiting mass.
    mid = math.log1p((1 - low) * bad / (1 - bad)) if a == bad else math.log(flat)
    return (2 * a - bad) * slope - (1 - bad) * mid


def floor_coverage(divergence, factor=2.0, mass=1.0):
    """Lower bound on fraction within factor among natural paths in a set of given mass."""
    if not 0 < mass <= 1 or divergence < 0:
        raise ValueError((divergence, mass))
    if divergence >= required(mass, factor):
        return 0.0
    low, high = 0.0, mass
    for _ in range(61):
        x = (low + high) * 0.5
        if required(x, factor) > divergence:
            high = x
        else:
            low = x
    return 1 - high / mass


def limits():
    rows = []
    for h in (1, 4, 8, 32, 50):
        for factor in (2, 10):
            for coverage in (0.5, 0.9, 0.95):
                for mass in (1.0, 0.99, 0.1, 0.01, 1e-4, 1e-8):
                    threshold = required((1 - coverage) * mass, factor)
                    rows.append(
                        dict(
                            horizon=h,
                            factor=factor,
                            min_coverage=coverage,
                            event_mass=mass,
                            sequence_kl=threshold,
                            per_token=threshold / h,
                        )
                    )
    table("kl_limits", rows)
