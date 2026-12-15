"""KL decomposition for the pooled Qwen replay. No fitting or changes to any LLM."""

import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2] / "artifacts/qwen-rate-edit-20261215"


def read_panel():
    manifest = json.loads((BASE / "result/result.json").read_text())
    assert manifest["targets"] == [[264, 31838], [264, 15352], [264, 4145], [264]]
    counts, rows = [], []
    with np.load(BASE / "result/logp.npz") as archive:
        assert set(archive) == set(manifest["replay"])
        for pid, info in manifest["replay"].items():
            with np.load(BASE / "panel" / (pid + ".npz")) as inputs:
                freq = inputs["count"].astype(float)
            prob = np.exp(archive[pid].astype(float)[:, :, :4])
            assert len(freq) == info["pairs"] and freq.sum() == info["n"]
            assert prob.shape == (len(freq), 2, 4)
            np.testing.assert_allclose(
                np.einsum("n,nij->ij", freq / freq.sum(), prob),
                [info["before"], info["after"]],
                rtol=3e-6,
                atol=1e-12,
            )
            # Five disjoint events. First three are subevents of token 264.
            rows.append(
                np.concatenate(
                    [
                        prob[:, :, :3],
                        prob[:, :, 3:] - prob[:, :, :3].sum(2, keepdims=True),
                        1 - prob[:, :, 3:],
                    ],
                    axis=2,
                )
            )
            counts.append(freq)
    n, k = np.concatenate(counts), np.concatenate(rows)
    assert n.sum() == 20888773 and (n > 0).all() and (k > 0).all()
    return n, k[:, 0], k[:, 1]


def average(d, rows):
    return np.einsum("i,ij->j", d, rows)


def response(d, rows):
    return np.diag(average(d, rows)) - rows.T @ (d[:, None] * rows)


def tilt(rows, lam):
    w = rows * np.exp(lam)
    norm = w.sum(1)
    return w / norm[:, None], np.log(norm)


def optimum(d, rows, target):
    # Gauge fixes the final log-weight at zero. Newton with backtracking.
    lam = np.zeros(rows.shape[1])
    for _ in range(60):
        q, log_z = tilt(rows, lam)
        grad = average(d, q) - target
        if np.max(abs(grad)) < 1e-12:
            return q, lam, float(target @ lam - d @ log_z)
        step = np.linalg.solve(response(d, q)[:-1, :-1], grad[:-1])
        descent = grad[:-1] @ step
        for j in range(40):
            s = 0.5**j
            candidate = lam.copy()
            candidate[:-1] -= s * step
            _, log_next = tilt(rows, candidate)
            if (
                d @ (log_next - log_z) - target @ (candidate - lam)
                <= -s * 1e-4 * descent + 1e-15
            ):
                lam = candidate
                break
        else:
            raise ArithmeticError("No descent step")
    raise ArithmeticError("Moment equations did not converge")


def analyze(n, before, after):
    d = n / n.sum()
    p, target = average(d, before), average(d, after)
    q, lam, dual = optimum(d, before, target)
    mismatch = float(abs(average(d, q) - target).max())

    def cost(a, b):
        return float(np.sum(average(d, a * np.log(a / b))))

    def posterior(a, mass):
        return d[:, None] * a / mass

    back = posterior(before, p)
    np.testing.assert_allclose(back.sum(0), 1, atol=1e-11, rtol=0)
    # Compute the new rates from the old event-conditioned input laws.
    weights = np.exp(lam)
    z = np.einsum("ij,j->i", before, weights)
    via_inverse = p * weights * np.sum(back / z[:, None], axis=0)
    np.testing.assert_allclose(via_inverse, target, atol=2e-11, rtol=0)
    marginal = float(target @ np.log(target / p))
    actual = cost(after, before)
    optimum_cost = cost(q, before)
    excess = cost(after, q)
    posterior_motion = np.sum(
        posterior(after, target) * np.log(posterior(after, target) / back), axis=0
    )
    np.testing.assert_allclose(
        [dual, actual, actual],
        [optimum_cost, optimum_cost + excess, marginal + target @ posterior_motion],
        atol=2e-11,
        rtol=0,
    )
    c = response(d, before)
    total = np.diag(p) - np.outer(p, p)
    centered = before - p
    np.testing.assert_allclose(
        c + centered.T @ (d[:, None] * centered), total, atol=1e-11, rtol=0
    )
    # Extremal Rayleigh quotients for contrasts. Set last coordinate to zero.
    factor = np.linalg.cholesky(total[:-1, :-1])
    w = np.linalg.solve(factor, np.eye(len(factor)))
    fractions = np.linalg.eigvalsh(w @ c[:-1, :-1] @ w.T)
    return dict(
        categories=[
            " a structured",
            " a comprehensive",
            " a simple",
            "other after 264",
            "not 264",
        ],
        distinct_inputs=len(d),
        occurrences=int(n.sum()),
        before=p.tolist(),
        after=target.tolist(),
        log_tilts=lam.tolist(),
        marginal_kl=marginal,
        min_conditional_kl=optimum_cost,
        observed_category_kl=actual,
        unavoidable_posterior_kl=optimum_cost - marginal,
        excess_category_kl=excess,
        posterior_kl_by_category=posterior_motion.tolist(),
        conditional_fraction_by_category=(c.diagonal() / total.diagonal()).tolist(),
        conditional_fraction_spectrum=fractions.tolist(),
        max_mass_error=mismatch,
        duality_gap=abs(optimum_cost - dual),
        pythagoras_error=abs(actual - optimum_cost - excess),
    )


if __name__ == "__main__":
    print(json.dumps(analyze(*read_panel()), indent=2, allow_nan=False))
