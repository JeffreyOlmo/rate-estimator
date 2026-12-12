import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen3_5ForCausalLM

from rate_estimator import train, sequence_reverse as reverse


def test_strict_mask_and_legacy_readout():
    torch.manual_seed(1)
    cfg = dict(vocab=13, hidden=7, depth=4, width=12, heads=3)
    strict = reverse.SequenceReverseEstimator(**cfg)
    legacy = reverse.SequenceReverseEstimator.from_config(cfg)
    assert strict.strict_prefix and not legacy.strict_prefix
    legacy.load_state_dict(strict.state_dict())
    tape = torch.randn(6, 4, 7, requires_grad=True)
    positions, winners = torch.tensor([1, 3, 5]), torch.tensor([3, 8, 2])
    without, assisted = strict(winners, tape, positions)
    assert torch.autograd.grad(without.sum(), tape, allow_unused=True)[0] is None
    for i, t in enumerate(positions.tolist()):
        independent = legacy(winners[i : i + 1], tape[:t], torch.tensor([t - 1]))[1]
        torch.testing.assert_close(assisted[i], independent[0])
        grad = torch.autograd.grad(assisted[i].square().sum(), tape, retain_graph=True)[
            0
        ]
        assert grad[t:].count_nonzero() == 0 and grad[t - 1].abs().sum() > 0


def test_default_cli_split_training_and_resume(tmp_path, monkeypatch, qwen_config):
    model_dir = tmp_path / "subject"
    Qwen3_5ForCausalLM(qwen_config).save_pretrained(model_dir)
    a, b = reverse.TRIGGER

    def native_rows(traces, count):
        assert traces["exclude_reference_rows"] and count == 4096
        for i in range(20):
            rows = [dict(row=j, token_ids=[4 + j % 3, 8]) for j in range(6)]
            rows.append(dict(row=6, token_ids=[5, 6, a, b]))
            yield f"wc_{i:04d}", (1, i + 2), rows

    monkeypatch.setattr(reverse, "posteriorbench_rows", native_rows)
    t, v = reverse.load_sequences({"exclude_reference_rows": True})
    assert len(t) == 15 and list(v) == [f"wc_{i:04d}" for i in range(0, 20, 4)]
    assert all(group.ids == list(range(6)) for group in (*t.values(), *v.values()))
    # Exercise the no-config CLI and its real dispatch with a tiny local Qwen.
    real_run = train.run

    def tiny(settings, output, resume, **options):
        assert settings["recipe"] == "qwen_sequence_reverse"
        return real_run(
            settings
            | dict(subject={"model": str(model_dir)}, width=12, heads=3, updates=1),
            output,
            resume,
            **options,
        )

    monkeypatch.setattr(
        sys, "argv", ["rate-estimator-pretraining", "--output", str(tmp_path)]
    )
    monkeypatch.setattr(train, "run", tiny)
    train.main()
    root = tmp_path / "qwen-sequence-reverse-strict-prefix"
    ck = torch.load(root / "latest.pt", weights_only=True)
    assert ck["settings"]["config"]["strict_prefix"] and len(ck["history"]) == 1
    assert ck["validation"][-1]["positions"] == 40
    assert all(np.isfinite(ck["validation"][-1][k]) for k in ("with_ce", "without_ce"))
    settings = json.loads(
        (Path(__file__).parents[1] / "configs/default.json").read_text()
    )
    cfg = settings | dict(
        subject={"model": str(model_dir)}, width=12, heads=3, updates=2
    )
    real_run(cfg, tmp_path, resume=True)
    resumed = torch.load(root / "latest.pt", weights_only=True)
    real_run(cfg | dict(run="fresh"), tmp_path)
    fresh = torch.load(tmp_path / "fresh/latest.pt", weights_only=True)
    for k in resumed["weights"]:
        torch.testing.assert_close(resumed["weights"][k], fresh["weights"][k])
    with pytest.raises(ValueError, match="checkpoint's mask"):
        real_run(cfg | dict(strict_prefix=False), tmp_path, resume=True)

    # Missing flag on an archived reverse checkpoint means inclusive on resume.
    del ck["settings"]["config"]["strict_prefix"]
    torch.save(ck, root / "latest.pt")
    real_run(cfg, tmp_path, resume=True)
    assert (
        torch.load(root / "latest.pt", weights_only=True)["settings"]["config"][
            "strict_prefix"
        ]
        is False
    )
