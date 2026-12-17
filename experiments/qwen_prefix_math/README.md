# Qwen continuation rates and competition math

This experiment asks whether a model that reads past Qwen training steps can
predict the probability of Qwen's *next* answer well enough to improve it by
gradient ascent. The decisive measurement is success from fresh generations
on unseen questions. A lower estimator loss alone cannot answer that question.

## What changes after a step

The subject is the digest-pinned Qwen3.5-0.8B text tower. A rank-16 adapter
adds `up(down(h))` after the last normalization, before the original tied
vocabulary projection. Only these 32,768 parameters change. This limits the
experiment to a readout intervention. The frozen tower still runs for every
sampled token, so a different sampled token can change all later hidden states.

For update *t*, four disjoint prompts generate continuations under weights
*t − 1*. The subject minimizes 90% mean native token cross-entropy and 10%
cross-entropy of its drawn answer. Each record contains the original tokens,
the immutable final hidden states and their adapted values immediately before
and after training. No verified answer is supplied at this stage.

After the optimizer step, the new weights generate two independent draws per
fitting prompt (48 prompts) and per validation prompt (8 prompts). The same
decoding batch includes the next four training prompts. Only the first draw
for each of those four becomes training data. The next step starts from that
exact checkpoint. Over 32 updates this yields 128 training trajectories,
3,072 estimator targets and 512 validation targets. No static continuation
corpus is used. All three groups have disjoint prefixes, including across time.
The full native paths, including seams, are screened before use.

The 1,024-token visible prefix includes the complete question, four options,
reference material and four worked demonstrations. Each rollout draws 256
unrestricted tokens at temperature 1. End tokens count as ordinary tokens
within that fixed horizon. A fixed five-token cue is appended and a single
answer is drawn from the four possible letter tokens. We track early end
tokens and early closures of the thinking block. No loss is assigned to the cue.

## What the estimator sees

Every example sees the prefix text and up to 16 preceding groups of four
training records, including the newest update. Each record has 32 pooled
prefix slots, 32 pooled continuation slots and one answer slot. The attention
window thus contains up to 4,160 history slots. Each continuation or answer
slot includes the base hidden state, the current adapter residual and the
change induced by its update. Position and age embeddings separate the slots.

A three-layer width-128 reader uses causal attention within the query and
cross-attention to this history. No hidden state from the query's Qwen pass
enters the reader. The answer head reads the last visible prefix position.
The target is the drawn answer marginalized over the unseen continuation.
A second head predicts a uniformly sampled native token with only its left
context visible. Their occurrence-weighted cross-entropies receive equal
weight. True answer probabilities from Qwen are reserved for diagnostics.

Each of two estimator seeds starts paired models from identical weights with
the same batches. Both use AdamW. The recursive arm also learns tensor-specific
corrections from cumulative future predictive cross-entropy. It propagates
first-order update sensitivities for four steps and stops derivatives through
the loss-gradient inputs. This is a truncated approximation. Validation
gradients never train the update rule. Both arms must go five 64-step checks
without a 0.003-nat material improvement after at least 384 total updates.
The minimum validation CE selects weights, including step zero if necessary.
The run extends from 1,536 to 4,096 steps if needed and blocks downstream
optimization if either seed fails the plateau rule. A plateau does not imply
the answer head learned meaningful sensitivities. Inspect action CE separately.

## Downstream comparison

The public [Hendrycks MATH data](https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval/tree/0530c78699ea5e8eb5530600900e1f328b48acad)
is converted to four-choice questions with integer answers. Each four-question
group has the same ordered options and each label is correct once. Every
complete block therefore gives an options-only policy 25% expected accuracy.
Templates are deduplicated across splits. The 512 optimization questions come
from the original train split and the first 512 evaluation questions come
from the original test split. Both panels are evenly divided between levels
4 and 5. These scores cannot be compared directly to open-response MATH.

All methods start from the same self-trained Qwen adapter. The original
pretrained adapter is evaluated separately. AdamW, learning rate, gradient
clipping, minibatch order and a common maximum displacement equal to the
observed self-training displacement are shared. The objective for each
optimizer is arithmetic mean probability of a correct single attempt.

* RLOO draws four independent continuations per prompt with the current
  model. Its score-function gradient includes reasoning and answer tokens.
  Scoring a sampled path from its frozen base states is exact for this adapter.
* The frozen estimators backpropagate the predicted correct-answer probability
  through the newest record into Qwen's adapter. Each optimization step
  measures an archived training group before and after the adapter update,
  cycling through groups. These fixed-token probes are distinct from the
  fresh training rollouts used to fit the estimator. This change in the
  history distribution is a limitation. The transfer report compares
  predicted shifts with fresh samples at the selected weights.
* The starting policy's sampling controls are plurality voting with uniform
  tie breaking and oracle pass@k. Pass@k requires knowing whether a draw
  succeeded. It is an upper bound for choosing among the sampled answers.

All subject checkpoints are fixed before test scoring. Evaluation uses four
fresh paired attempts per question. For single-attempt accuracy we average the
true probability of the correct letter conditional on each realized scratchpad.
This integrates out the last random choice. Reports include raw sampled
accuracy, level-stratified question and option-group bootstrap intervals,
separate estimator seeds and paired changes. These intervals are conditional
on the trained weights and do not quantify all training-seed uncertainty.

## Compute convention

Count two FLOPs per matrix multiply-accumulate. Include full attention
rectangles, native fallback delta-rule work, shared prompt prefill, cache
branching, forced cue, output projections and replay recomputation. The first
actual estimator update counts forward and backward matrix work with PyTorch,
then charges that constant price for subsequent same-shape updates. Exclude
elementwise operations, optimizer arithmetic, memory traffic, offline bank
creation, estimator training and repeated draws used only for measurement.
These are algorithmic FLOPs, independent of measured wall time.

One attempt costs 1,541,334,498,240 FLOPs. Four cached attempts cost
2,788,836,830,976. The maximum online training spend is their difference times
512, or 638,721,194,360,832 FLOPs per arm. Divide actual training spend by
512 and add the cost of one attempt for the plotted per-question price.
The intermediate measurement is the first complete step reaching one third
of this budget. It can overshoot the two-sample cost. Use recorded costs.
Changing the number of future questions changes the amortized comparison.

## Reproduction and artifacts

From the repository root, install the optional dependencies and prepare the pinned public files. The asset command checks SHA-256 digests before building the four-choice splits. Repeating it reuses verified downloads.

```sh
python -m pip install -e '.[qwen,modal]'
rate-estimator assets
rate-estimator assets --verify-only
python -m experiments.qwen_prefix_math.smoke
```

The smoke check uses two prompts and four reasoning tokens on CPU. It writes a fresh output file and refuses to overwrite one. Use `--out runs/another-smoke.json` for a repeat. See the [split manifest](../../results/math-manifest.json) and [CPU diagnostics](../../results/math-smoke.json). These check generation and replay. No complete competition benchmark score is claimed here.

**Both commands below launch paid GPU work.** After setting up Modal, create a volume once with `modal volume create rate-estimator-runs`. To reuse a different volume, set `RATE_VOLUME` in your shell before launching either stage. Choose unused output names. Start these
commands in separate terminals or in sequence. The second waits locally
until the first finishes successfully before requesting a GPU.

```sh
modal run --detach -m experiments.qwen_prefix_math.launch::launch --stage bank --name qwen_prefix_math_bank_repeat
modal run --detach -m experiments.qwen_prefix_math.launch::launch --stage pipeline --name qwen_prefix_math_pipeline_repeat --source qwen_prefix_math_bank_repeat
```

The bank saves its raw samples, records and weights on the project volume.
Only summary files and per-question evaluation scores are mirrored under
`artifacts/<name>/`. Separate `estimate` and `benchmark` stages are available
for rerunning just one stage on a completed parent. A launched GPU call
can be followed again with `python -m experiments.qwen_prefix_math.launch artifacts/<name>`.

| File | Contents |
| --- | --- |
| bank.json | Qwen update and sampling diagnostics |
| updates.json | Reconstructed pre/post checks and next-prompt distribution shift |
| rates.json | Validation curves, selected checkpoints, live gradients and stale-history ablation |
| trace_*.json | Per-step losses and recursive update diagnostics |
| optimization.json | Training objective traces, actual online FLOPs and unused budget |
| benchmark.json | One-attempt rates, plurality voting, oracle pass rates and confidence intervals |
| questions.json | Per-question probabilities and actions for paired comparisons |
| transfer.json | Predicted and realized shifts, including a zero-change comparison |
| comparison.json | Compute curve and paired contrasts against RL, sampling and the other estimator |

The CPU diagnostic in `smoke.py` uses the pinned pretrained weights on two
disjoint offline prompts. It checks the distribution at the next prompt and
compares sampled log probabilities with replay. Its short run assesses the
implementation only. The unit tests use synthetic fixtures for speed.
