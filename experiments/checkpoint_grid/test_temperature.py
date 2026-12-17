import torch
import torch.nn.functional as F
from .temperature_bank import beta, annealed, COLD
from .temperature_fit import report_test
from .test_greedy import fixture


def test_schedule_and_sampling():
    assert beta(0) == 0 and beta(COLD // 2) == 1 and beta(COLD) is None
    assert all(beta(i + 1) > beta(i) for i in range(COLD - 1))

    class LM:
        def __call__(self, input_ids, use_cache):
            self.last_hidden_state = F.one_hot(input_ids, 4).float()
            return self

    p = torch.zeros(4096, 1, dtype=torch.long)

    def rate(b):
        s = annealed(LM(), 3 * torch.eye(4), p, b, torch.Generator().manual_seed(23))
        return (s[:, 1] == 0).float().mean()

    assert abs(rate(0) - 0.25) < 0.03
    assert abs(rate(1) - torch.tensor([3.0, 0, 0, 0]).softmax(0)[0]) < 0.03
    assert rate(None) == 1


def test_report_clock():
    n, h = fixture()
    y = torch.zeros(257, 3, 5, dtype=torch.long)
    indices = torch.arange(200, 257, 8)
    scores, test = report_test(n, h, y, indices)
    assert len(scores["by_step"]) == 8
    assert scores["final"]["neighbor_steps"] == [255] and scores["neighbor_tv"] == 0
    assert test["keys"][:, 0].tolist() == indices.tolist()
