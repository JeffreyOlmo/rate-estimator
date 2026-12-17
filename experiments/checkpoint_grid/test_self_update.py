"""CPU checks for online block sensitivities against an explicit autograd unroll."""

from copy import deepcopy
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from .self_update import VectorRule


def fixture():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(217)
        net = nn.Linear(3, 3, dtype=torch.double)
        x = torch.randn(9, 6, 3, dtype=torch.double) * 4
        # Delay one coordinate's first signal to exercise the clipped direction.
        x[:5, :, 2] = 0
        x[5, :, 2] = 30
        y = torch.randint(3, (9, 6))
        y[5] = 2
    return net, list(zip(x, y))


def test_two_block_adjoint_matches_autograd_with_detached_gradient_inputs():
    """Six updates, then two more, each scored by its following pre-update CE."""
    net, stream = fixture()
    rule = VectorRule(net, horizon=6)
    with torch.no_grad():
        rule.phi.copy_(rule.phi.new_tensor([[0.65, -0.8], [-0.3, 0.4]]))
    # Keep an independent differentiable model of the trajectory. Only the
    # update's input gradients and resulting moments are constants in this graph.
    theta = tuple(p.detach().clone().requires_grad_() for p in net.parameters())
    m = [torch.zeros_like(p) for p in theta]
    v = [torch.zeros_like(p) for p in theta]
    phi = rule.phi.detach().clone().requires_grad_()
    coefficients = 0.5 * phi.tanh()
    block = []
    captured = []
    rule.meta.register_step_pre_hook(
        lambda *_: captured.append(rule.adjoint.detach().clone())
    )
    clipped = saturated = False
    for t, (x, y) in enumerate(stream, 1):
        lr = 0.012 + 0.002 * t
        loss = F.cross_entropy(F.linear(x, *theta), y)
        raw = torch.autograd.grad(loss, theta, retain_graph=True)
        if t > 1:
            block.append(loss)
        F.cross_entropy(net(x), y).backward()
        result = rule.step(lr, last=t == len(stream))
        norm = torch.cat([g.flatten() for g in raw]).norm()
        assert result["grad_norm"] == pytest.approx(norm.item(), abs=1e-11)
        if t in (7, 9):
            expected, grad = torch.autograd.grad(sum(block), (coefficients, phi))
            torch.testing.assert_close(captured[-1], expected, atol=1e-11, rtol=1e-10)
            torch.testing.assert_close(rule.phi.grad, grad, atol=1e-11, rtol=1e-10)
            assert result["meta_grad"] == pytest.approx(grad.norm().item(), abs=1e-11)
            assert not rule.adjoint.any()
            # The just-updated coefficients apply to this very optimizer step.
            # Start a fresh graph here, retaining the Adam moments across blocks.
            block.clear()
            theta = tuple(p.detach().requires_grad_() for p in theta)
            phi = rule.phi.detach().clone().requires_grad_()
            coefficients = 0.5 * phi.tanh()
        else:
            assert result["meta_grad"] is None
        next_theta = []
        for i, (p, g) in enumerate(zip(theta, raw)):
            clipped |= norm.item() > 1
            g = g.detach() * min(1.0, 1.0 / (norm.item() + 1e-6))
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.98 * v[i] + 0.02 * g.square()
            denom = (v[i] / (1 - 0.98**t)).sqrt() + 1e-8
            adam = (m[i] / (1 - 0.9**t)) / denom
            instant = g / denom
            saturated |= instant.abs().max().item() > 2
            a, b = coefficients[i]
            step = (1 + a) * adam + b * instant.clamp(-2, 2)
            next_theta.append((1 - lr * 0.02) * p - lr * step)
        theta = tuple(next_theta)
        for got, want in zip(net.parameters(), theta):
            torch.testing.assert_close(got, want, atol=1e-11, rtol=1e-10)
            assert got.grad is None
    assert len(captured) == 2 and clipped and saturated


@pytest.mark.parametrize("learned", [False, True])
def test_no_residual_equals_plain_clipped_adamw(learned):
    net, stream = fixture()
    net.unused = nn.Parameter(torch.ones(2, dtype=torch.double))
    ref = deepcopy(net)
    rule = VectorRule(net, horizon=len(stream), learned=learned)
    opt = torch.optim.AdamW(
        ref.parameters(), lr=0.0, weight_decay=0.02, betas=(0.9, 0.98)
    )
    for t, (x, y) in enumerate(stream, 1):
        lr = 0.005 * t
        F.cross_entropy(net(x), y).backward()
        F.cross_entropy(ref(x), y).backward()
        norm = nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
        opt.param_groups[0]["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        row = rule.step(lr)
        assert row["grad_norm"] == norm.item() and row["meta_grad"] is None
        if learned:
            assert row["cosine"] == pytest.approx(1.0)
        else:
            assert row["cosine"] is None and not rule.traces
        for a, b in zip(net.parameters(), ref.parameters()):
            assert torch.equal(a, b)
    assert not rule.phi.any() and rule.phi.grad is None
    assert rule.names.index("unused") not in rule.traces


def test_meta_step_changes_actual_direction_against_same_state_adamw():
    net, stream = fixture()
    rule = VectorRule(net, horizon=2, meta_lr=0.4)
    for x, y in stream[:2]:
        F.cross_entropy(net(x), y).backward()
        assert rule.step(0.03)["meta_grad"] is None
    before = nn.utils.parameters_to_vector(net.parameters()).detach()
    ref, opt = deepcopy((net, rule.optimizer))
    x, y = stream[2]
    F.cross_entropy(ref(x), y).backward()
    nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
    opt.step()
    F.cross_entropy(net(x), y).backward()
    stats = rule.step(0.03)
    baseline = nn.utils.parameters_to_vector(ref.parameters()).detach() - before
    actual = nn.utils.parameters_to_vector(net.parameters()).detach() - before
    cosine = F.cosine_similarity(baseline, actual, dim=0).item()
    assert stats["meta_grad"] > 0 and rule.phi.abs().max() > 0
    assert cosine < 0.9999
    assert stats["cosine"] == pytest.approx(cosine, abs=1e-12)


def test_same_prefix_is_independent_of_future_labels():
    def replay(change_at):
        net, stream = fixture()
        rule = VectorRule(net, horizon=3)
        rows = []
        for t, (x, y) in enumerate(stream, 1):
            loss = F.cross_entropy(net(x), (y + int(t >= change_at)) % 3)
            loss.backward()
            stats = rule.step(0.02, last=t == len(stream))
            rows.append(
                (
                    nn.utils.parameters_to_vector(net.parameters()).detach(),
                    rule.phi.detach().clone(),
                    stats["meta_grad"],
                )
            )
        return rows

    a, b = replay(6), replay(10)
    assert [t for t, (_, _, g) in enumerate(a, 1) if g is not None] == [4, 7, 9]
    for left, right in zip(a[:5], b[:5]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    # A different current batch changes weights immediately, but only changes
    # the rule itself once the block's following observations have arrived.
    assert not torch.equal(a[5][0], b[5][0])
    assert torch.equal(a[5][1], b[5][1])
    assert not torch.equal(a[6][1], b[6][1])


def test_invalid_rates_and_single_final_observation():
    net, stream = fixture()
    with pytest.raises(ValueError):
        VectorRule(net, horizon=0)
    rule = VectorRule(net, horizon=1)
    x, y = stream[0]
    F.cross_entropy(net(x), y).backward()
    for lr in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            rule.step(lr)
        assert rule.iteration == 0
    assert rule.step(0.01, last=True)["meta_grad"] is None
