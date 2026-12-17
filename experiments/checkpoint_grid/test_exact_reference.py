import numpy as np
import torch
from .exact_reference import grouped_logsumexp, summarize


def test_collisions_and_very_small_rates():
    # Two equally likely prefixes. Both map to y=0 and y=2, y=1 has a single preimage.
    z = torch.tensor([[1.0, -150.0, 3.0], [-43.0, 10.0, -1000.0]], dtype=torch.float64)
    inv = np.array([0, 1, 0, 2, 0, 3])
    lp = z.log_softmax(1).flatten().numpy() - np.log(2)
    logq = grouped_logsumexp(lp, inv, 4)
    for i in range(4):
        np.testing.assert_allclose(
            logq[i], np.logaddexp.reduce(lp[inv == i]), atol=1e-14
        )
    assert logq[-1] < -1000 and np.isfinite(logq).all()
    assert summarize(logq)["below"]["30"]["n"] == 2


def test_temperature_mass_conservation():
    gen = torch.Generator().manual_seed(600)
    z = torch.randn(7, 128, dtype=torch.float64, generator=gen)
    inv = torch.randint(21, (7 * 128,), generator=gen).numpy()
    for t in (1.0, 0.5, 0.25):
        lp = (z / t).log_softmax(1).flatten().numpy() - np.log(len(z))
        q = grouped_logsumexp(lp, inv, 21)
        np.testing.assert_allclose(
            np.exp(q), np.bincount(inv, weights=np.exp(lp)), rtol=1e-13
        )
        assert abs(summarize(q)["total_mass"] - 1) < 1e-12
