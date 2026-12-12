import json
from pathlib import Path

import torch

from rate_estimator import arc_train, train
from rate_estimator.arc_model import LayerwiseSinglePositionEstimator


def test_arc_dispatch_and_nested_panels(monkeypatch, tmp_path):
    settings = json.loads(
        (Path(__file__).parents[1] / "configs/gelu-arc-winner-id-128.json").read_text()
    )
    monkeypatch.setattr(arc_train, "run", lambda cfg, *a, **kw: cfg["recipe"])
    assert train.run(settings, tmp_path) == "gelu_arc_winner_id_128"
    vocab = 180
    width = 16
    law = torch.arange(1, vocab + 1).double()
    law /= law.sum()
    gen = torch.Generator().manual_seed(7)
    expected_mass, _ = arc_train.ordered_qwen_law(
        law, 64, torch.Generator().manual_seed(7)
    )
    seen = []

    def children(subject, prefix, tokens):
        seen.extend(tokens.tolist())
        return torch.ones(len(tokens), 2, width), tokens

    monkeypatch.setattr(arc_train, "children", children)
    monkeypatch.setattr(
        arc_train, "native_tape", lambda subject, x: torch.ones(1, x.size(1), 4, width)
    )
    from types import SimpleNamespace

    embedding = torch.randn(vocab, width)
    subject = SimpleNamespace(device="cpu", embed=SimpleNamespace(W_E=embedding))
    prefix, law, panel, winners, target = arc_train.example(subject, (1, 2), law, gen)
    assert len(set(seen)) == 128
    torch.testing.assert_close(target, expected_mass[winners])
    assert target.count_nonzero() == 64
    codes = torch.nn.functional.normalize(embedding[winners], dim=-1)
    torch.testing.assert_close(panel.value_activations[:, 0], 1 + codes * width**0.5)
    model = LayerwiseSinglePositionEstimator(vocab, width, 2, 32, 4, read_depth=2)
    direct, assisted = model.forward_batch([(prefix, law, panel)])
    expected = model(prefix, law, panel)
    for batch, one in zip((direct, assisted), expected):
        torch.testing.assert_close(batch[0], one)
    loss = sum(arc_train.winner_ce(v[0], winners, target) for v in (direct, assisted))
    loss.backward()
    assert model.stages[0].branch.out_proj.weight.grad.abs().sum() > 0
