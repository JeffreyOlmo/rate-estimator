import json
import sys

import pytest
import torch
from transformers import Qwen3_5ForCausalLM
from rate_estimator.data import load_corpus
from rate_estimator.model import RateEstimator
from rate_estimator.scan import PROTOCOL, PhraseOccurrence
from rate_estimator.predict import main as predict
from rate_estimator.subject import load_reader
from rate_estimator.teacher import replay_batch
from rate_estimator.train import run


def test_train_resume_and_predict(tmp_path, qwen_config, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(42)
    Qwen3_5ForCausalLM(qwen_config).save_pretrained(tmp_path / "subject")
    source = tmp_path / "rows.jsonl"
    with source.open("w") as f:
        for pid, prompt in [("a", [1, 2]), ("b", [2, 3, 4])]:
            for i, tokens in enumerate([[5, 7], [5, 8], [6, 7], [6, 8], [5, 8]]):
                print(
                    json.dumps(
                        dict(
                            prompt_id=pid,
                            row=i,
                            split="train" if i < 3 else "validation",
                            prompt_token_ids=prompt,
                            token_ids=tokens,
                        )
                    ),
                    file=f,
                )
    cfg = dict(
        run="test",
        updates=1,
        subject={"model": str(tmp_path / "subject")},
        traces=dict(format="jsonl", source=str(source)),
        training=dict(
            width=8,
            stages=2,
            heads=2,
            records_per_step=2,
            eval_interval=1,
            eval_draws=1,
        ),
    )
    train, _ = load_corpus(cfg["traces"])
    subject = load_reader(cfg["subject"], "cpu")
    prompt = [1, 2]
    branches = [5, 6]
    winners = []
    for u in branches:
        _, p = subject.deployed_inputs(torch.tensor(prompt + [u]))
        winners.append(p[-1].argmax().item())
    trace = replay_batch(subject, [(train["a"], 0)], 4, "cpu")[0]
    gold = torch.zeros(64, dtype=torch.double)
    gold.scatter_add_(
        0, torch.tensor(winners), torch.tensor([2 / 3, 1 / 3], dtype=torch.double)
    )
    torch.testing.assert_close(trace[-1].to_dense()[0], gold)
    path = run(cfg, tmp_path / "resume")
    ck = torch.load(path, weights_only=True)
    assert ck["config"]["deployed_input"] == "prefix"
    assert (
        ck["training_history"][0]["ce"] > 0
        and ck["training_history"][0]["assisted_ce"] > 0
    )
    cfg["updates"] = 2
    path = run(cfg, tmp_path / "resume", resume=True)
    a = torch.load(path, weights_only=True)
    b = torch.load(run(cfg, tmp_path / "fresh"), weights_only=True)
    # Resume replays cached subject branches with potentially different batch shapes.
    # The sampler and Adam moments resume exactly; FP32 branch reads can differ by roundoff.
    assert [r["step"] for r in a["training_history"]] == [1, 2]
    for x, y in zip(a["training_history"], b["training_history"], strict=True):
        for term in ("ce", "assisted_ce"):
            assert x[term] == pytest.approx(y[term], rel=1e-6, abs=1e-7)
    for key, saved in a["weights"].items():
        expected = b["weights"][key]
        if key.endswith(".in_proj_bias"):
            # Adding a common key bias shifts all attention logits equally.
            # Its true gradient is zero; Adam can amplify cancellation roundoff.
            for idx in (0, 2):  # query and value bias
                torch.testing.assert_close(
                    saved.chunk(3)[idx], expected.chunk(3)[idx], atol=1e-6, rtol=1e-5
                )
        else:
            torch.testing.assert_close(saved, expected, atol=1e-6, rtol=1e-5)
    model = RateEstimator.from_checkpoint(a)
    queries = [[5, 7], [6], [6, 4, 2]]
    torch.testing.assert_close(
        PhraseOccurrence(model, subject, prompt).scores(queries),
        PhraseOccurrence(RateEstimator.from_checkpoint(b), subject, prompt).scores(
            queries
        ),
        atol=1e-7,
        rtol=1e-6,
    )
    # The original width-512 checkpoints use the original config spelling.
    a["settings"] = {
        "inputs": {"subject": cfg["subject"], "target_law": "recorded_responses"},
        "training": {"temperature": 0.0},
    }
    archived = tmp_path / "archived.pt"
    torch.save(a, archived)
    prefix = tmp_path / "prompt.json"
    prefix.write_text(json.dumps(prompt))
    capsys.readouterr()
    for checkpoint in (path, archived):
        monkeypatch.setattr(
            sys,
            "argv",
            ["predict", str(checkpoint), str(prefix), "--query-sequence", "5", "7"],
        )
        predict()
        got = json.loads(capsys.readouterr().out)
        assert got["protocol"] == PROTOCOL and got["query"] == [5, 7]
        assert got["score"] == pytest.approx(
            PhraseOccurrence(model, subject, prompt).scores([[5, 7]]).item()
        )
    monkeypatch.setattr(
        sys, "argv", ["predict", str(path), str(prefix), "--query-token", "7"]
    )
    predict()
    got = json.loads(capsys.readouterr().out)
    act, law = subject.deployed_inputs(torch.tensor(prompt))
    expected = (
        model(act, law, prompt_lengths=[len(prompt)])[-1].double().softmax(-1)[7].item()
    )
    assert got["rate"] == pytest.approx(expected)


def test_default_attention_reaches_generated_history_and_isolates_branches():
    from rate_estimator.teacher import BranchStates

    torch.manual_seed(52)
    model = RateEstimator(7, 5, 2, 8, 2, read_depth=2)
    tape = torch.randn(9, 2, 5, requires_grad=True)
    law = torch.rand(9, 7).softmax(-1)
    children = torch.randn(9, 2, 2, 5, requires_grad=True)
    branches = [BranchStates(pair, torch.tensor([0.4, 0.6])) for pair in children]
    layout = dict(prompt_lengths=[2, 1], segment_lengths=[5, 4])
    memories = []
    hook = model.stages[-1].history.register_forward_pre_hook(
        lambda _, args: memories.append(args[2])
    )
    try:
        deployed, assisted = model(tape, law, branches, **layout)
    finally:
        hook.remove()
    torch.testing.assert_close(deployed, model(tape, law, **layout))
    for cut, visible in [(0, [0]), (3, [0, 1, 2, 3]), (7, [5, 6, 7])]:
        for outputs in (deployed, assisted):
            history_grad, tape_grad, child_grad = torch.autograd.grad(
                outputs[cut, 3], (memories[0], tape, children),
                retain_graph=True, allow_unused=True,
            )
            for grad in (history_grad, tape_grad):
                assert grad.flatten(1).abs().sum(1).nonzero().flatten().tolist() == visible
            if outputs is deployed:
                assert child_grad is None
            else:
                assert child_grad.flatten(1).abs().sum(1).nonzero().flatten().tolist() == [cut]


def test_prompt_only_checkpoint_gradients_only_reach_the_fixed_prompt_tape():
    torch.manual_seed(810)
    model = RateEstimator(7, 5, 2, 8, 2, read_depth=2, deployed_input="prompt_prefix_softmax")
    actual = torch.randn(9, 2, 5, requires_grad=True)
    law = torch.rand(9, 7).softmax(-1).detach().requires_grad_()
    logits = model(actual, law, prompt_lengths=[2, 3], segment_lengths=[5, 4])
    separate = torch.cat(
        [
            model(actual[:5], law[:5], prompt_lengths=[2]),
            model(actual[5:], law[5:], prompt_lengths=[3]),
        ]
    )
    torch.testing.assert_close(logits, separate)
    for cut, prompt in [(0, [0]), (4, [0, 1]), (8, [5, 6, 7])]:
        tape, probs, attention = torch.autograd.grad(
            logits[cut, 3],
            (actual, law, model.stages[0].history.in_proj_weight),
            retain_graph=True,
        )
        assert torch.where(tape.abs().sum((1, 2)) > 1e-9)[0].tolist() == prompt
        assert torch.where(probs.abs().sum(1) > 1e-9)[0].tolist() == sorted(
            set(prompt + [cut])
        )
        assert attention.abs().max().item() > 1e-6


def test_uniform_input_only_changes_the_deployed_path():
    from rate_estimator.teacher import BranchStates

    torch.manual_seed(31)
    params = dict(vocab=13, native_width=8, stages=2, width=8, heads=2, read_depth=2)
    original = RateEstimator(**params)
    uniform = RateEstimator(**params, deployed_input="prompt_uniform")
    uniform.load_state_dict(original.state_dict())
    tape = torch.randn(8, 2, 8, requires_grad=True)
    law = torch.randn(8, 13).softmax(-1).requires_grad_()
    branches = [BranchStates(torch.randn(1, 2, 8), torch.ones(1)) for _ in range(8)]
    packing = dict(segment_lengths=[4, 4], prompt_lengths=[2, 2])
    direct, assisted = uniform(tape, law, branches, **packing)
    _, control = original(tape, law, branches, **packing)
    torch.testing.assert_close(assisted, control)
    torch.testing.assert_close(direct, uniform(tape, law, **packing))
    assert not torch.allclose(direct[1], direct[2])
    assert not torch.allclose(direct[5], direct[6])
    legacy = RateEstimator.from_checkpoint(
        dict(
            config={k: v for k, v in uniform.config.items() if k != "format_version"},
            weights=uniform.state_dict(),
        )
    )
    old_direct, old_assisted = legacy(tape, law, branches, **packing)
    torch.testing.assert_close(old_direct[1:4], old_direct[1].expand(3, -1))
    torch.testing.assert_close(old_assisted, assisted)
    tg, pg = torch.autograd.grad(direct[3, 0], (tape, law))
    for grad in (tg, pg):
        assert grad[:2].abs().max() > 0
        assert grad[2:].count_nonzero() == 0
    restored = RateEstimator.from_checkpoint(
        dict(config=uniform.config, weights=uniform.state_dict())
    )
    torch.testing.assert_close(direct, restored(tape, law, **packing))
