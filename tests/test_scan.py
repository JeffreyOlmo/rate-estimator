import itertools

import numpy as np
import pytest
import torch

from rate_estimator.model import RateEstimator
from rate_estimator.scan import PhraseOccurrence, first_hit_curve
from test_phrase import setup


@pytest.mark.parametrize("query", [(1,), (0, 0), (0, 1, 0), (1, 1, 1)])
def test_first_hit_matches_enumerated_paths(query):
    horizon = 5
    n = len(query)
    symbols = sorted(set(query))
    rates = np.random.default_rng(71).dirichlet(np.ones(3), size=(horizon, n))
    curve = first_hit_curve(query, symbols, rates[:, :, symbols])
    for length in range(horizon + 1):
        hit = 0.0
        for tokens in itertools.product(range(3), repeat=length):
            weight = 1.0
            for t, token in enumerate(tokens):
                prefix = tokens[:t]
                k = max(k for k in range(n) if k == 0 or prefix[-k:] == query[:k])
                weight *= rates[t - k, k, token]
                if tokens[t + 1 - n : t + 1] == query:
                    # Sum each first-hit path once, irrespective of its unused suffix.
                    hit += weight / (3 ** (length - t - 1))
                    break
        assert curve[length] == pytest.approx(hit)


@torch.inference_mode()
@pytest.mark.parametrize("legacy", [False, True])
def test_scan_matches_independent_serial_point_masses_and_length_mixture(legacy):
    model, reader = setup()
    if legacy:
        old = {
            k: v
            for k, v in model.config.items()
            if k not in ("format_version", "deployed_input")
        }
        model = RateEstimator.from_checkpoint(
            dict(config=old, weights=model.state_dict())
        )
    prompt, horizon = [1, 4, 2], 6
    probe = PhraseOccurrence(model, reader, prompt, window=horizon)
    queries = [[0], [4, 4], [0, 4, 0], [2] * 7]
    mixed = probe.scores(queries, length_counts={0: 1, 3: 3, 6: 6}, batch_size=2)
    torch.testing.assert_close(
        mixed, probe.scores(queries, length_counts={0: 1, 3: 3, 6: 6}, batch_size=5)
    )
    assert reader.calls == [([prompt], None)]
    tape, laws = reader.deployed_inputs(torch.tensor(prompt))
    state = (model.subject_distribution(laws) + model.input_distribution(laws))[None]
    fixed = []
    causal = torch.ones(len(prompt), len(prompt), dtype=torch.bool).triu(1)
    for i, block in enumerate(model.stages):
        obs = block.observed_read(state, tape[None], i)
        fixed.append(state + obs)
        before = state + block.free_context(state, obs, causal)
        state = block.finish(before + block.predict(before))

    def step(law, memories, t):
        state = model.input_distribution(law)[None, None]
        state = model.position_deployed_input(state, torch.tensor(len(prompt) - 1 + t))
        new = []
        for block, keys in zip(model.stages, memories, strict=True):
            new.append(torch.cat((keys, state), dim=1))
            context = block.history(block.norm(state), keys, keys, need_weights=False)[
                0
            ]
            before = state + context
            state = block.finish(before + block.predict(before))
        return model.rate_head(model.output_norm(state))[0, 0].softmax(-1), new

    for i, q in enumerate(queries[:-1]):
        symbols = sorted(set(q))
        arr = np.zeros((horizon, len(q), len(symbols)))
        marginal, mem = laws[-1], fixed
        for start in range(horizon):
            arr[start, 0] = marginal[symbols].numpy()
            fork = mem
            for k, token in enumerate(q[:-1], 1):
                forced = torch.zeros_like(marginal)
                forced[token] = 1
                out, fork = step(forced, fork, start + k - 1)
                arr[start, k] = out[symbols].numpy()
            marginal, mem = step(marginal, mem, start)
        expected = first_hit_curve(q, symbols, arr)
        assert mixed[i].item() == pytest.approx(
            0.3 * expected[3] + 0.6 * expected[6], rel=2e-6
        )
    assert mixed[-1] == 0
    if legacy:
        # The width-256 one-step readout uses the entire real prefix.
        expected = model.rate_head(model.output_norm(state))[0]
        torch.testing.assert_close(model(tape, laws, prompt_lengths=[1]), expected)
