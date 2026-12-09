import json
import sys

import torch

from rate_estimator import predict
from rate_estimator.rollout import PromptPhraseRollout, query_tensor
from test_phrase import setup


def test_posttrained_checkpoint_cli_encodes_only_prompt_and_uses_terminal_head(
    tmp_path, monkeypatch, capsys
):
    model, reader = setup()
    net = PromptPhraseRollout(model, steps=50)
    prompt = [2, 7, 3]
    query = [4, 2]
    settings = dict(
        estimator=model.config,
        window=50,
        subject={},
        objective="phrase_in_next_50_emitted_tokens",
    )
    path = tmp_path / "rollout.pt"
    torch.save(dict(settings=settings, weights=net.state_dict()), path)
    tokens = tmp_path / "prompt.json"
    tokens.write_text(json.dumps(prompt))
    with torch.no_grad():
        features = reader.deployed_inputs(torch.tensor(prompt))
        state = net.terminal([features])
        expected = (
            net.logits(state, torch.tensor([0]), query_tensor([query], "cpu"))
            .double()
            .sigmoid()
        )
    reader.calls.clear()
    monkeypatch.setattr(predict, "load_reader", lambda *_: reader)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys, "argv", ["predict", str(path), str(tokens), "--query-sequence", "4", "2"]
    )
    predict.main()
    result = json.loads(capsys.readouterr().out)
    assert reader.calls == [([prompt], None)]
    assert result["steps"] == 50 and result["score"] == expected.item()
