"""Offline checks for the public interface and archived comparison panel."""

import math
import sys
from pathlib import Path

import pytest
import torch

from experiments.checkpoint_grid import dashboard, train
from experiments.checkpoint_grid.test_greedy import fixture
from rate_estimator.assets import fetch
from rate_estimator.bounds import compare, check
from rate_estimator.cli import main
from rate_estimator.scoring import Scorer
from sequence_rates.marker.holdout import exclude_adjacent_pair


def test_demo(tmp_path, monkeypatch):
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["rate-estimator", "demo", "--out", str(out)])
    main()
    model, objective, control = train.restore(out / "ce_history.pt")
    assert objective == "ce" and not control
    assert not model.config.query_activations
    assert "ce_step" in dashboard.snapshot(out)
    with pytest.raises(SystemExit):
        main()


def test_asset_integrity(tmp_path):
    src = tmp_path / "source"
    src.write_bytes(b"abc")
    dest = tmp_path / "dest"
    good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    with pytest.raises(ValueError):
        fetch(src.as_uri(), dest, "bad", False)
    assert not dest.exists()
    fetch(src.as_uri(), dest, good, False)
    fetch(src.as_uri(), dest, good, True)
    dest.write_bytes(b"changed")
    with pytest.raises(ValueError):
        fetch(src.as_uri(), dest, good, False)
    assert dest.read_bytes() == b"changed"


def test_public_scoring():
    model, history = fixture()
    scorer = Scorer(model, model.memory(history))
    tokens = [[0, 1, 2, 3, 4]]
    result = scorer.log_rates(tokens * 2)
    assert result.shape == (2,) and result[0] == result[1] < 0
    for bad in ([], tokens[0], [[0] * 4], [[17] * 5], [[-1] * 5], [[1.2] * 5]):
        with pytest.raises(ValueError):
            scorer.log_rates(bad)


def test_lookup(monkeypatch, capsys):
    import json

    monkeypatch.setattr(sys, "argv", ["rate-estimator", "lookup"] + ["15"] * 5)
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["observed"] == 93878 / 10_000_000
    assert result["archived_gpu_rates"]["greedy"] == pytest.approx(0.008297148)
    with pytest.raises(ValueError):
        compare([-1] * 5)


def test_bounds():
    assert not compare([123] * 5)["in_common_panel"]
    assert compare([15] * 5)["count"] == 93878
    report = check()
    assert report["greedy"]["empirical_2x"] == 301
    assert report["annealed"]["likelihood_2x"] == 0


def test_full_trajectory():
    pair = (21826, 1636)
    data = dict(
        prompts=torch.tensor([[*pair], [0, pair[0]], [0, 0], [0, 0]]),
        outputs=torch.tensor([[0, 0], [pair[1], 0], [*pair], [1, 2]]),
        states=torch.arange(4),
    )
    retained, removed = exclude_adjacent_pair(data, pair)
    assert removed == 3 and retained["states"].tolist() == [3]


@pytest.mark.parametrize("arm", ["greedy", "annealed"])
def test_pretrained_when_installed(arm):
    if not Path(f"data/{arm}.safetensors").exists():
        pytest.skip("Run rate-estimator checkpoint to exercise the downloaded weights")
    from rate_estimator import load_grid
    from rate_estimator.bounds import panel

    model = load_grid(arm)
    rows = panel()
    ids = list(rows)[:2]
    scores = model.log_rates(ids)
    for y, score in zip(ids, scores):
        expected = math.log(float(rows[y]["continued_" + arm]))
        assert abs(score.item() - expected) < 0.15  # FP32 vs archived BF16.
    with pytest.raises(ValueError, match="Excluded"):
        model.log_rates([[0, 0, 0, 21826, 1636]])
