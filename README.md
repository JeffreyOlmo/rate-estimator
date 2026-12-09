# Rate estimator

Train a small transformer to predict which token a frozen Qwen3.5 model will choose greedily after consuming one more input token. The estimator produces a normalized distribution over Qwen’s vocabulary. The same pretrained weights can score a contiguous phrase anywhere in a response using the prompt-attending readout below.

## Train

```sh
python -m pip install -e .
rate-estimator-pretraining configs/default.json
rate-estimator-pretraining configs/default.json --resume
```

The [example](configs/default.json) reproduces the width-512, two-layer design with four attention heads and eight responses per update. It uses a pinned Qwen3.5-0.8B and 20 PosteriorBench prompts, with 5,000 training and 256 validation responses per prompt. The loader excludes released reference rows before forming the split. Weights, optimizer state, validation metrics and split row IDs go under `runs/<run>/`. Resume checks the trace contents and run settings. Increase `updates` to extend a run.

At each response cut, collect the next input tokens observed after that exact prefix. For each distinct token, run Qwen on the prefix plus that token and record its greedy winner. Weight each winner by how often the input token occurred at the cut. A child seen three times contributes three votes. This histogram is the target for two cross-entropies:

- **CE_without** uses Qwen’s prefix-conditioned next-input softmax. Each estimator layer attends to its own causal states on the fixed prompt.
- **CE_with** also reads Qwen activations at the observed positions and on candidate child branches. Its attention over estimator history is causal within each response. Candidate branches enter at their own cut.

Both paths use the same vocabulary head. Sum their cross-entropies, average over cuts within a response, and give each prompt equal total weight. Backpropagation through the prompt states updates the estimator. Qwen stays frozen.

To use your own traces, set `traces` to `{"format":"jsonl","source":"rows.jsonl"}`. Supply Qwen token IDs, including the prompt’s normal chat formatting. Each prompt needs disjoint training and validation row IDs.

```jsonl
{"prompt_id":"p1","row":0,"split":"train","prompt_token_ids":[12,34],"token_ids":[56,78]}
{"prompt_id":"p1","row":1,"split":"validation","prompt_token_ids":[12,34],"token_ids":[56,90]}
```

For a B200 on Modal, install `.[modal]` and run `modal run --detach run_modal.py --config configs/default.json`. The launcher stores checkpoints on the `rate-estimator-runs` volume under `runs/<run>/`. Local training defaults to native replay. On a supported CUDA system, install `.[fused]` to use `--replay fused` or `--replay fused_cached`.

## Predict

Supply the fixed chat-formatted prompt as a JSON array of token IDs. To score a contiguous phrase appearing **at least once anywhere in the emitted response**, pass its token IDs in order. A singleton uses the same command.

```sh
rate-estimator-predict runs/posteriorbench-greedy/latest.pt prompt.json --query-sequence 123 456 789
```

For `a b c`, encode the prompt, then consume each phrase token causally. Both Qwen and the estimator can attend to the entire prompt. The first query token has identity rotary encoding. Later tokens have offsets 1 and 2 relative to it. Attention from phrase queries into prompt keys uses content scores without a cross-boundary rotary offset. The result is the entry for `c` in the vocabulary softmax **after consuming `c`**. The command reports this as `score` with protocol `prompt_attention_phrase_local_zero_v2`. Phrase-occurrence calibration is empirical because pretraining supervises the one-step greedy event.

To read the trained **one-step** probability for output token 42, use `--query-token 42`. Omit the query option to return that distribution over the whole vocabulary. If the input file also contains an observed response prefix, add `--prompt-length N` for the one-step readout, where `N` counts the fixed prompt tokens.

The [tests](tests) exercise greedy label construction, checkpoint resume, causal prompt and phrase attention, and the prediction command with a tiny local Qwen model. Run them with `python -m pip install -e '.[test]'` and `python -m pytest -q`.
