# Rate estimator

Train a small transformer to predict which token a frozen Qwen3.5 model will choose greedily after consuming one more input token. The estimator produces a normalized distribution over Qwen’s vocabulary. The default phrase recipe then posttrains a terminal occurrence head on a deterministic, prompt-conditioned estimator rollout.

## Train

```sh
python -m pip install -e .
rate-estimator-pretraining configs/default.json
rate-estimator-pretraining configs/default.json --resume
```

The [example](configs/default.json) reproduces the width-512, two-layer design with four attention heads and eight responses per update. It uses a pinned Qwen3.5-0.8B and 20 PosteriorBench prompts, with 5,000 training and 256 validation responses per prompt. The loader excludes released reference rows before forming the split. Weights, optimizer state, validation metrics and split row IDs go under `runs/<run>/`. Resume checks the trace contents and run settings. Increase `updates` to extend a run.

At each response cut, collect the next input tokens observed after that exact prefix. For each distinct token, run Qwen on the prefix plus that token and record its greedy winner. Weight each winner by how often the input token occurred at the cut. A child seen three times contributes three votes. This histogram is the target for two cross-entropies:

- **CE_without** uses Qwen’s next-token softmax and frozen activations at each observed position. Each estimator layer attends to its own states across the prompt and the observed Qwen generation, through the current cut. Each packed response has its own causal mask.
- **CE_with** uses that same causal context and additionally reads Qwen activations after each observed candidate next input. These branch reads enter only the assisted prediction at their own cut.

Both paths use the same vocabulary head. Sum their cross-entropies, average over cuts within a response, and give each prompt equal total weight. A later cut’s loss backpropagates through estimator states at earlier prompt and response positions. Qwen stays frozen. The default `deployed_input` is `prefix`, as in the width-512 CE-only pretraining run. Resuming a checkpoint uses its saved attention and position settings.

To use your own traces, set `traces` to `{"format":"jsonl","source":"rows.jsonl"}`. Supply Qwen token IDs, including the prompt’s normal chat formatting. Each prompt needs disjoint training and validation row IDs.

```jsonl
{"prompt_id":"p1","row":0,"split":"train","prompt_token_ids":[12,34],"token_ids":[56,78]}
{"prompt_id":"p1","row":1,"split":"validation","prompt_token_ids":[12,34],"token_ids":[56,90]}
```

For a B200 on Modal, install `.[modal]` and run `modal run --detach run_modal.py --config configs/default.json`. The launcher stores checkpoints on the `rate-estimator-runs` volume under `runs/<run>/`. Local training defaults to native replay. On a supported CUDA system, install `.[fused]` to use `--replay fused` or `--replay fused_cached`.

## Posttrain and predict phrase occurrence

Pretraining saves the width-512 warm start at update 2,496. From the same working directory, run:

```sh
rate-estimator-posttraining
rate-estimator-predict runs/phrase-rollout/latest.pt prompt.json --query-sequence 123 456 789
```

Posttraining samples 32 fixed prompts per update, draws two eligible parent phrases per prompt and includes their eligible prefixes. Separate recorded responses supply the empirical probability that each contiguous phrase occurs at least once in the first 50 emitted tokens. It trains the estimator and its terminal phrase head jointly with Bernoulli cross-entropy and AdamW at 0.0001. It checks validation every 32 updates and stops after eight checks without a 0.5 percentage-point gain in held-out within-2× accuracy. Use `--resume` to continue an interrupted run.

Prediction encodes the prompt once with Qwen. The first estimator step receives Qwen’s last prompt softmax. Each later step receives the preceding estimator output softmax and attends to the prompt and earlier estimator states. The terminal head reads the ordered query (one to three token IDs) after 50 steps. This default generates zero Qwen continuation tokens. For posttrained checkpoints, `--window N` reads the same head early and changes the compute budget; the training target remains the 50-token event.

The [Tokyo Skytree worked example](docs/examples/tokyo-skytree/README.md) asks whether Qwen will say “large” within 50 reply tokens. It computes the first propagation loss under Qwen’s own next-token probabilities. It includes all vocabulary contributions, a verifier and the [general proof](docs/cotrained_rate_estimator_certificate.md).

## Predict phrase occurrence with a pretraining-only checkpoint

Supply the fixed chat-formatted prompt as a JSON array of token IDs. To score a contiguous phrase appearing **at least once anywhere in the emitted response**, pass its token IDs in order. A singleton uses the same command.

```sh
rate-estimator-predict runs/posteriorbench-greedy/latest.pt prompt.json --query-sequence 123 456 789
```

The default scan covers 50 future tokens. Use `--window N` for a fixed horizon. To reproduce the length averaging in the PosteriorBench evaluation, use `--length-counts counts.json` with a training-only response-length histogram for this prompt, e.g. `{"47": 10, "50": 90}`. This averages fixed-window scores using normalized counts and assumes the supplied length mixture represents the target responses.

1. Run Qwen once on the prompt. Cache the causal estimator states at each layer. Qwen’s next-token softmax at the last prompt token is the first distribution, `D[0]`.
2. Advance the estimator with `D[t]` as its input law. It attends to the prompt states and its earlier scan states. Its normalized vocabulary output becomes `D[t+1]`.
3. To score `a b c` starting at offset `t`, take the first factor from `D[t][a]`. Fork the estimator history just before that offset. Feed one-hot `a` into the estimator to get the distribution for the next token, then one-hot `b` on the same fork to read the probability of `c`. The free scan continues independently. Checkpoints with a separate estimator position encoding use the cut index `prompt_length - 1 + t` on both paths.
4. Track the longest matching phrase prefix at each offset. Once the whole phrase matches, accumulate that path’s mass and stop counting it. This handles overlapping occurrences, including repeated tokens. Grade against the fraction of responses containing the phrase at least once.

The CLI reports the protocol `estimator_only_onehot_first_hit_v1`. In Python, construct `rate_estimator.scan.PhraseOccurrence(model, reader, prompt, window=50)` once and call `.scores(queries)` to reuse the scan. The recurrence computes first-hit probability under the scan’s transition estimates. Its agreement with Qwen on emitted phrases is empirical because the pretrained head learned a one-step greedy event.

In full-prefix pretraining, positional information comes from Qwen’s observed activations. The scan uses the checkpoint’s saved position convention.

## Predict a one-step greedy rate

To read the trained **one-step** probability for output token 42, use `--query-token 42`. Omit the query option to return that distribution over the whole vocabulary. If the input file also contains an observed response prefix, add `--prompt-length N` for the one-step readout, where `N` counts the fixed prompt tokens.

The [tests](tests) exercise greedy label construction, checkpoint resume, causal prompt and phrase attention, and the prediction command with a tiny local Qwen model. Run them with `python -m pip install -e '.[test]'` and `python -m pytest -q`.
