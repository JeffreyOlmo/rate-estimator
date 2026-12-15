"""Full categorical KL under a deterministic training law, with nonlinear rate constraints."""

import torch
from torch.nn import functional as F

RIDGE = 0.25
HEAD_DAMPING = 0.001


def norm_adjoint(z, gain, eps, dh):
    inv = torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
    n = z * inv
    v = gain * dh
    return inv * (v - n * (v * n).mean(-1, keepdim=True))


def norm_tangent(z, gain, eps, dz):
    return gain * norm_adjoint(z, 1, eps, dz)


def head_fisher(h, prob, mass):
    """Exact full-softmax Fisher restricted to the editable readout rows."""
    blocks = []
    for i in range(prob.size(1)):
        row = []
        for j in range(i + 1):
            w = mass * prob[:, i] * (float(i == j) - prob[:, j])
            row.append((h.T * w[None]) @ h)
        blocks.append(row)
    return torch.cat(
        [
            torch.cat([blocks[max(i, j)][min(i, j)] for j in range(len(blocks))], 1)
            for i in range(len(blocks))
        ]
    )


def grouped_delta(p, shift):
    """Log normalizer, edited selected probabilities and exact forward KL.

    All unedited logits have zero displacement. Factor out the shift on this
    complementary group to keep the calculation accurate near equality.
    """
    z = torch.log1p((p * shift.expm1()).sum(1, keepdim=True))
    lr = shift - z
    kl = (p * (lr.expm1() - lr)).sum(1)
    kl += (1 - p.sum(1)) * ((-z).expm1() + z).flatten()
    return z, p * lr.exp(), kl


def rate_jac(logp, paths, weights):
    """Derivative w.r.t. selected log probabilities before the softmax pullback."""
    m = paths.size(1) - 1
    lp = sum(logp[paths[:, i], i] for i in range(m))
    events = torch.cat([lp[:, None] + logp[paths[:, -1], m:], lp[:, None]], 1)
    joint = weights[:, None] * events.exp()
    rates = joint.sum(0)
    post = joint / rates
    coeff = logp.new_zeros(4, *logp.shape)
    for i in range(m):
        coeff[:, paths[:, i], i] = post.T
    for i in range(3):
        coeff[i, paths[:, -1], m + i] = post[:, i]
    return rates, coeff


def constrained_step(H, g, J, rhs):
    """Solve the positive definite quadratic subproblem with linear equalities."""
    factor = torch.linalg.cholesky(H)
    inv = torch.cholesky_solve(torch.cat([g[None], J]).T.contiguous(), factor)
    grad, dual = inv[:, 0], inv[:, 1:]
    mu = torch.linalg.solve(J @ dual, rhs + J @ grad)
    return dual @ mu - grad, mu


def difference(p, shift):
    """Use the full vocabulary and avoid cancellation for very small shifts."""
    z = torch.log1p((p * shift.expm1()).sum(1, keepdim=True))
    lr = shift - z
    delta = p * lr.expm1()
    kl = (p * (lr.expm1() - lr)).sum(1)
    return delta, kl, delta.abs().sum(1) * 0.5


def context_mass(paths, counts, other, first, second):
    mass = torch.zeros(len(first), device=first.device, dtype=torch.float64)
    for pid, idx in paths.items():
        d = counts[pid] / len(paths)
        mass[idx[:, 0]] = d
        mass[idx[:, 1]] = d * first[idx[:, 0]].double()
        if idx.shape[1] == 3:
            mass[idx[:, 2]] = mass[idx[:, 1]] * second[idx[:, 1]].double()
    for idx, count in other:
        mass[idx] = count / len(paths)
    mass /= mass.sum()
    if not torch.isfinite(mass).all() or mass.min() <= 0:
        raise ValueError("Expected a positive context mass at every training state")
    return mass


def event_law(paths, counts, pid, length):
    prompts = list(paths) if pid is None else [pid]
    index = torch.cat([paths[p][:, : length + 1] for p in prompts])
    law = torch.cat([counts[p] for p in prompts]) / len(prompts)
    return index, law


class OutputProblem:
    """Fixed hidden states and full-softmax probabilities of the editable rows."""

    def __init__(self, hidden, selected, index, law, mass):
        self.h0, self.p0 = hidden, selected.double()
        self.index, self.law, self.mass = index, law, mass
        self.penalty = None
        self.base = rate_jac(self.p0.log(), self.index, self.law)[0]
        if not torch.isfinite(self.base).all() or (self.base <= 0).any():
            raise ValueError("Each event must have a positive finite rate")

    def output_terms(self, u):
        h = self.h0.double()
        _, q, kl = grouped_delta(self.p0, h @ u.T)
        return self.derivatives(h, q, self.mass @ kl, u, None)

    def derivatives(self, h, q, loss, u, aux):
        rates, jac = rate_jac(q.log(), self.index, self.law)
        j = jac - q * jac.sum(2, keepdim=True)
        J = (j.transpose(1, 2) @ h).flatten(1)
        H = head_fisher(h, q, self.mass)
        if self.penalty is None:
            # Per-row scale from the exact initial Fisher. A small positive
            # ridge remains even on rare rows and is fixed throughout fitting.
            k = q.size(1)
            blocks = H.view(k, h.size(1), k, h.size(1))
            b = torch.stack([blocks[i, :, i] for i in range(k)])
            v = torch.ones_like(b[:, :, :1])
            for _ in range(16):
                v = F.normalize(b @ v, dim=1)
            eig = ((b @ v) * v).sum((1, 2))
            self.penalty = (HEAD_DAMPING * eig.clamp_min(1e-12))[:, None]
        H.diagonal().add_(self.penalty.expand_as(u).flatten())
        g = ((self.mass[:, None] * (q - self.p0)).T @ h + self.penalty * u).flatten()
        obj = loss + 0.5 * (self.penalty * u.square()).sum()
        return rates, loss, obj, H, g, J, (aux, jac, h, q)

    def restore(self, target, h, q, u, H):
        """Backtrack a minimum-cost rate correction, with internal weights fixed."""
        factor = torch.linalg.cholesky(H)
        for _ in range(12):
            _, probs, _ = grouped_delta(q, h @ u.T)
            rates, jac = rate_jac(probs.log(), self.index, self.law)
            err = (target / rates).log()
            if err.abs().max() < 1e-9:
                break
            j = jac - probs * jac.sum(2, keepdim=True)
            J = (j.transpose(1, 2) @ h).flatten(1)
            dual = torch.cholesky_solve(J.T.contiguous(), factor)
            du = (dual @ torch.linalg.solve(J @ dual, err)).view_as(u)
            for i in range(12):
                candidate = u + du * (0.5**i)
                _, new, _ = grouped_delta(q, h @ candidate.T)
                rates = rate_jac(new.log(), self.index, self.law)[0]
                if (target / rates).log().norm() < err.norm():
                    u = candidate
                    break
            else:
                raise ArithmeticError("Rate restoration failed")
        return u

    def _fit_rows(self, target, conservative):
        if (
            target.shape != (4,)
            or not torch.isfinite(target).all()
            or (target <= 0).any()
            or target[-1] >= 1
            or target[:3].sum() >= target[-1]
        ):
            raise ValueError(
                "The three positive event rates must sum to less than the prefix rate, which must be below one"
            )
        u = self.p0.new_zeros(self.p0.shape[1], self.h0.shape[1])
        history = []

        def record(tag, terms):
            rates, loss, obj = terms[:3]
            err = (target / rates).log()
            history.append(
                dict(
                    stage=tag,
                    kl=float(loss),
                    objective=float(obj),
                    max_log_error=float(err.abs().max()),
                    rates=rates.tolist(),
                )
            )
            return err

        for _ in range(22 if conservative else 12):
            parts = self.output_terms(u)
            err = record("output", parts)
            step, _ = constrained_step(*parts[3:6], err)
            if err.abs().max() < 2e-7 and step.norm() < 1e-5:
                break
            if conservative:
                # The common pair has highly concentrated, nonlinear marginals.
                # Compare finite feasible trials instead of taking the tangent step.
                h = self.h0.double()
                best = float(parts[2]) if err.abs().max() < 1e-7 else float("inf")
                next_u = u
                for alpha in (0.5, 0.25, 0.125, 0.0625, 0.03125):
                    cand = self.restore(
                        target, h, self.p0, u + alpha * step.view_as(u), parts[3]
                    )
                    _, _, kl = grouped_delta(self.p0, h @ cand.T)
                    cur = float(
                        self.mass @ kl + 0.5 * (self.penalty * cand.square()).sum()
                    )
                    if cur < best:
                        next_u = cand
                        break
                if next_u is u:
                    break
                u = next_u
            else:
                u = u + step.view_as(u)
        return u, parts[3], history, record

    def fit_output(self, target, conservative=True):
        """Finish with the constraints restored and check the exported FP32 rows."""
        u, H, history, record = self._fit_rows(target, conservative)
        u = self.restore(target, self.h0.double(), self.p0, u, H).float()
        err = record("finished", self.output_terms(u.double()))
        if not torch.isfinite(err).all() or err.abs().max() > 1e-6:
            raise ArithmeticError(
                "FP32 output edit missed the requested rates. Try smaller changes or more diverse histories."
            )
        return u, history


class Geometry(OutputProblem):
    def __init__(self, model, r, x, paths, counts, other):
        self.r, self.x = r.float(), x.float()
        self.w, self.e = model.orig, model.embedding
        self.norm = model.lm.norm
        self.gain, self.eps = 1 + self.norm.weight.float(), self.norm.eps
        self.h0 = self.norm(self.r + self.x @ self.w.T)
        self.p = self.h0.new_empty(len(x), len(self.e))
        self.mean = torch.empty_like(self.h0)
        for sl in self.slices():
            self.p[sl] = (self.h0[sl] @ self.e.T).softmax(1)
            self.mean[sl] = self.p[sl] @ self.e
        self.paths, self.counts = paths, counts
        self.mass = context_mass(
            paths,
            counts,
            other,
            self.p[:, 264],
            self.p[:, 24142] if any(i.shape[1] == 3 for i in paths.values()) else None,
        )
        self.q = torch.empty_like(self.p)

    def slices(self):
        for a in range(0, len(self.x), 384):
            yield slice(a, a + 384)

    def select(self, pid, prefix, tails):
        self.ids = prefix + tails
        self.index, self.law = event_law(self.paths, self.counts, pid, len(prefix))
        self.p0 = self.p[:, self.ids].double()
        self.base = rate_jac(self.p0.log(), self.index, self.law)[0]
        self.u0 = self.e[self.ids]
        self.penalty = None

    def evaluate(self, w, u):
        # Materialize all editable weights at FP32 precision before every joint step.
        z = self.r + self.x @ w.T
        h = self.norm(z)
        dh = h - self.h0
        shift = h @ u.float().T
        target = self.p0.clone()
        mean_diff = torch.empty_like(h)
        cost = self.mass.new_zeros(())
        for sl in self.slices():
            a = dh[sl] @ self.e.T
            a[:, self.ids] += shift[sl]
            delta, kl, _ = difference(self.p[sl], a)
            self.q[sl] = self.p[sl] + delta
            mean_diff[sl] = delta @ self.e
            target[sl] += delta[:, self.ids].double()
            cost += self.mass[sl] @ kl.double()
        return h.double(), target, cost, (z, mean_diff)

    def terms(self, w, u, joint):
        if not joint:
            return self.output_terms(u)
        h, q, loss, aux = self.evaluate(w, u)
        rates, loss, obj, H, g, J, data = self.derivatives(h, q, loss, u, aux)
        obj = obj + 0.5 * RIDGE * (w - self.w).square().sum()
        return rates, loss, obj, H, g, J, data

    def expand(self, w, u, data, mult, old_dir):
        # Full matrix gradient of the Lagrangian, without a frozen set of
        # weight directions. Include the previous direction in the next solve.
        (z, md), jac, h, q = data
        u32 = u.float()
        m = self.mean + md + q.float() @ u32
        d = self.mass[:, None].float() * (md + (q - self.p0).float() @ u32)
        j = torch.einsum("i,ink->nk", mult, jac).float()
        d -= j @ (self.u0 + u32) - j.sum(1, keepdim=True) * m
        grad = norm_adjoint(z, self.gain, self.eps, d).T @ self.x + RIDGE * (w - self.w)
        vec = -grad
        dirs = []
        if old_dir is not None:
            dirs.append(old_dir)
            vec = vec - (vec * old_dir).sum() * old_dir
        if vec.norm() > 1e-16:
            dirs.append(vec / vec.norm())
        if not dirs:
            raise ArithmeticError("Zero projected MLP gradient")
        dirs = torch.stack(dirs)
        tangent = norm_tangent(z, self.gain, self.eps, self.x @ dirs.transpose(1, 2))
        selected = tangent.double() @ (self.u0.double() + u).T
        ex = (tangent * m).sum(2).double()
        Jv = torch.einsum("ink,jnk->ij", jac, selected - ex[:, :, None])
        cross = (
            (self.mass[:, None] * q * (selected - ex[:, :, None])).transpose(1, 2) @ h
        ).flatten(1)
        gv = (tangent * (md + (q - self.p0).float() @ u32)).sum(2).double() @ self.mass
        gv += RIDGE * (dirs * (w - self.w)).sum((1, 2)).double()
        gram = torch.eye(len(dirs), device=w.device, dtype=torch.float64) * RIDGE
        for sl in self.slices():
            v = tangent[:, sl] @ self.e.T
            v[:, :, self.ids] = selected[:, sl].float()
            v -= ex[:, sl, None].float()
            a = (self.q[sl] * self.mass[sl, None].float()).flatten()
            v = v.flatten(1)
            gram += ((v * a) @ v.T).double()
        return dirs, cross, gram, gv, Jv

    def fit(self, target, joint_steps=8, conservative=False):
        if joint_steps < 0:
            raise ValueError("Expected a nonnegative number of joint steps")
        if joint_steps == 0:
            u, history = self.fit_output(target, conservative)
            return [(self.w, u), (self.w, u)], history
        w = self.w
        u, _, history, record = self._fit_rows(target, conservative)
        head = (self.w, u.float())
        if not history[-1]["max_log_error"] < 0.001:
            raise ArithmeticError("Initial readout solve did not reach the targets")
        old_dir = None
        for _ in range(joint_steps):
            parts = self.terms(w, u, True)
            err = record("joint", parts)
            H, g, J, data = parts[3:]
            _, mult = constrained_step(H, g, J, err)
            dirs, C, B, b, A = self.expand(w, u, data, mult, old_dir)
            large = torch.cat([torch.cat([H, C.T], 1), torch.cat([C, B], 1)])
            step, _ = constrained_step(
                large, torch.cat([g, b]), torch.cat([J, A], 1), err
            )
            dw = torch.einsum("i,ijk->jk", step[g.numel() :].float(), dirs)
            old_dir = dw / dw.norm().clamp_min(1e-20)
            alpha = 0.4 if conservative else 1.0
            u = u + alpha * step[: g.numel()].view_as(u)
            w = w + alpha * dw
            if conservative:
                new_h, new_q, _, _ = self.evaluate(w, torch.zeros_like(u))
                u = self.restore(target, new_h, new_q, u, H)
        # Restore finite constraints exactly using a nonlinear output solve,
        # keeping the final internal edit fixed. All VOCAB logits still count.
        h, q, _, _ = self.evaluate(w, torch.zeros_like(u))
        u = self.restore(target, h, q, u, H)
        final = (w, u.float())
        err = record("finished", self.terms(w, u.float().double(), True))
        if not err.abs().max() < 0.001:
            raise ArithmeticError("Joint solve did not reach the targets")
        return [head, final], history
