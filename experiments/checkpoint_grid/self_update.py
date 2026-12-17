"""Online truncated forward-mode differentiation of an estimator update rule."""

import math

import torch
from torch import nn


class VectorRule:
    """Tensor-specific mixtures of two coordinatewise directions.

    Linearize only the *loss-gradient inputs* by stopping their derivatives.
    Keep the actual AdamW state, clipping and decoupled weight decay. A trace
    per feature accumulates the derivative of the deployed weights with respect
    to each coefficient over the current block. No future batches are needed.
    """

    def __init__(self, net, *, horizon, meta_lr=0.03, learned=True):
        if horizon < 1 or not 0 < meta_lr < math.inf:
            raise ValueError("Invalid block length or meta learning rate")
        self.names, self.params = zip(*net.named_parameters())
        self.horizon = horizon
        self.learned = learned
        self.iteration = 0
        self.active_steps = [0] * len(self.params)
        self.optimizer = torch.optim.AdamW(
            self.params,
            lr=0.0,
            weight_decay=0.02,
            betas=(0.9, 0.98),
            fused=self.params[0].is_cuda,
        )
        self.phi = nn.Parameter(self.params[0].new_zeros(len(self.params), 2))
        self.meta = torch.optim.Adam([self.phi], lr=meta_lr, betas=(0.9, 0.98))
        self.traces = {}
        self.adjoint = torch.zeros_like(self.phi)

    def coefficients(self):
        # The residual is zero at initialization, with nonzero derivatives.
        return 0.5 * self.phi.tanh()

    @torch.no_grad()
    def observe(self, last):
        # Raw CE gradient, BEFORE gradient clipping. At step t, only the
        # deployed parameter state through update t-1 affects this loss.
        if not self.learned or not self.iteration:
            return None
        for idx, (a, b) in self.traces.items():
            g = self.params[idx].grad
            if g is not None:
                self.adjoint[idx, 0] += torch.dot(a.flatten(), g.flatten())
                self.adjoint[idx, 1] += torch.dot(b.flatten(), g.flatten())
        if self.iteration % self.horizon and not last:
            return None
        # Chain the accumulated sensitivity through the learned coefficient map.
        self.meta.zero_grad(set_to_none=True)
        with torch.enable_grad():
            self.coefficients().backward(self.adjoint)
        norm = self.phi.grad.norm().item()
        if not math.isfinite(norm):
            raise ArithmeticError("Nonfinite meta gradient")
        self.meta.step()
        self.adjoint.zero_()
        for a, b in self.traces.values():
            a.zero_()
            b.zero_()
        return norm

    @torch.no_grad()
    def step(self, lr, *, last=False):
        """Call immediately after backpropagating one pre-update batch mean CE."""
        if lr <= 0 or not math.isfinite(lr):
            raise ValueError("Invalid base learning rate")
        meta_grad = self.observe(last)
        norm = nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.step()
        self.iteration += 1
        cosine = None
        if self.learned:
            stats = self.phi.new_zeros(3, dtype=torch.float64)
            coeff = self.coefficients()
            group = self.optimizer.param_groups[0]
            decay = 1.0 - lr * group["weight_decay"]
            beta1, beta2 = group["betas"]
            for idx, p in enumerate(self.params):
                if p.grad is None:
                    continue
                # AdamW skips parameters with no gradient, including decay.
                self.active_steps[idx] += 1
                b1 = 1.0 - beta1 ** self.active_steps[idx]
                b2 = math.sqrt(1.0 - beta2 ** self.active_steps[idx])
                state = self.optimizer.state[p]
                denom = state["exp_avg_sq"].sqrt().div_(b2).add_(group["eps"])
                mom = (state["exp_avg"] / b1).div_(denom)
                instant = (p.grad / denom).clamp_(-2, 2)
                if idx not in self.traces:
                    self.traces[idx] = torch.zeros_like(p), torch.zeros_like(p)
                a, b = self.traces[idx]
                a.mul_(decay).add_(mom, alpha=-lr)
                b.mul_(decay).add_(instant, alpha=-lr)
                # AdamW has already applied its step. Add the parameter-wise
                # residual. Compare with the same-state AdamW update including
                # weight decay, recovering pre-update theta from its base step.
                base = mom.add(p, alpha=group["weight_decay"]).div_(decay)
                change = coeff[idx, 0] * mom + coeff[idx, 1] * instant
                p.add_(change, alpha=-lr)
                actual = base + change
                stats[0] += torch.dot(base.flatten(), actual.flatten())
                stats[1] += torch.dot(base.flatten(), base.flatten())
                stats[2] += torch.dot(actual.flatten(), actual.flatten())
            cosine = float(
                (stats[0] / (stats[1] * stats[2]).clamp_min(1e-40).sqrt()).clamp(-1, 1)
            )
        self.optimizer.zero_grad(set_to_none=True)
        return dict(grad_norm=float(norm), cosine=cosine, meta_grad=meta_grad)
