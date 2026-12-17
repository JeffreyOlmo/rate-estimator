import math
import torch
from torch.nn import functional as F
from .greedy_bank import greedy, retain
from .greedy_fit import GreedyEstimator, Config, Tower, splits, ce, log_rates, summarize
from experiments.rare_arc.qwen.native import PAIR


def fixture():
    torch.manual_seed(21)
    t = Tower(vocab=17, start=0, block=8, features=11)
    net = GreedyEstimator(torch.randn(17, 16), Config(16, 2, 4, 1, True, False), t)
    history = (
        torch.tensor([8, 16, 24]),
        torch.randint(17, (3, 9)),
        torch.randn(3, 8, 11),
    )
    return net, history


def test_causal_queries_and_cross_query_independence():
    net, h = fixture()
    mem = net.memory(h)
    y = torch.randint(17, (5, 5))
    depths = torch.arange(5)
    steps = 8 * depths
    got = net(mem, steps, y, depths)
    other = y.clone()
    other[torch.arange(5)[None] >= depths[:, None]] = 16
    torch.testing.assert_close(got, net(mem, steps, other, depths))
    for i in range(5):
        single = net(mem, steps[i : i + 1], y[i : i + 1], depths[i : i + 1])
        torch.testing.assert_close(got[i], single[0], atol=1e-5, rtol=1e-5)


def test_probability_and_gradients():
    net, h = fixture()
    m = net.memory(h)
    t = torch.arange(6)
    y = torch.randint(17, (6, 5))
    y[:3] = y[0]
    t[:3] = 0
    lp = log_rates(net, m, t, y)
    direct = sum(
        F.log_softmax(net(m, t * 8, y, torch.full_like(t, j)), 1)[
            torch.arange(6), y[:, j]
        ]
        for j in range(5)
    )
    torch.testing.assert_close(lp, direct)
    loss = ce(net, m, t, y)
    torch.testing.assert_close(loss, -lp.mean() / 5)
    loss.backward()
    assert net.history.weight.grad.norm() > 0 and net.vocab_out.weight.grad.norm() > 0


def test_splits_and_exclusion():
    tr, va, te = splits()
    assert [len(x) for x in (tr, va, te)] == [193, 32, 32]
    assert torch.cat((tr, va, te)).sort().values.tolist() == list(range(257))
    assert 256 in te
    x = torch.zeros(3, 6, 13, dtype=torch.long)
    for i, pos in enumerate((0, 7, 11)):
        x[i, i, pos : pos + 2] = torch.tensor(PAIR)
    kept, n = retain(x, 3)
    assert n == 3 and torch.equal(kept, x[:, 3:])


def test_greedy_and_metrics():
    class Toy:
        def __call__(self, input_ids, use_cache):
            self.last_hidden_state = F.one_hot((input_ids + 1) % 4, 4).float()
            return self

    p = torch.tensor([[3, 1], [2, 0]])
    assert greedy(Toy(), torch.eye(4), p).tolist() == [
        [3, 1, 2, 3, 0, 1, 2],
        [2, 0, 1, 2, 3, 0, 1],
    ]
    m = summarize(torch.tensor([1, 3]), torch.tensor([0.125, 0.625]).log())
    assert math.isclose(m["tv"], 0.25, abs_tol=1e-6)


def test_baseline_and_endpoints():
    from .greedy_fit import evaluate

    net, h = fixture()
    y = torch.zeros((257, 4, 5), dtype=torch.long)
    y[-1, 0, -1] = 1
    stats, events = evaluate(net, h, y, splits()[2])
    assert stats["2048"]["neighbor_tv"] == stats["2048"]["pooled_tv"] == 0.25
    assert stats["2048"]["unseen_mass"] == 0.25
    assert stats["2048"]["neighbor_steps"] == [2040] and stats["64"][
        "neighbor_steps"
    ] == [56, 72]
    assert events["counts"].sum() == 32 * 4
