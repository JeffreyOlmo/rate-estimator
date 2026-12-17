# Rate estimation from training history

How often will a language model produce a particular sequence when its input is unknown? This repository trains estimators on records of the model's past updates. A **checkpoint grid** pairs each training step with a masked prediction task. The **Qwen prefix/math pipeline** asks whether those predictions can guide a later update on a new question.

[Checkpoint grid](experiments/checkpoint_grid/README.md) · [Qwen estimators](experiments/checkpoint_grid/PILE_LARGE.md) · [Math pipeline](experiments/qwen_prefix_math/README.md) · [Formal results](docs/README.md) · [394 measured rates](research/paired_likelihood_bounds/common.csv)

## Start on CPU

Use Python 3.11 or 3.12 in a fresh environment. The demo and bounds check run offline after installation.

```sh
git clone https://github.com/JeffreyOlmo/rate-estimator.git
cd rate-estimator
python -m pip install -e .
rate-estimator demo
rate-estimator lookup 15 15 15 15 15
rate-estimator bounds
```

The demo trains a byte language model for eight steps and fits two estimators. One reads training history, the other sees only checkpoint times and visible query tokens. Both score 512 events. The demo writes models, losses and metrics to `runs/demo`. Choose `--out runs/second` to repeat it. The [grid guide](experiments/checkpoint_grid/README.md) covers training on your own text and opening the local dashboard.

The lookup prints the count, observed frequency, sampling interval and both archived forecasts for one sequence. It works with any five IDs in the [comparison table](research/paired_likelihood_bounds/common.csv). The bounds command recomputes simultaneous sampling intervals and checks the likelihood projections for the 394 most frequent outcomes in the Qwen study. It needs neither a model download nor the original corpus.

## Score a Qwen continuation

The question is how often **five greedy outputs** equal the requested IDs after a hidden eight-token Pile window. The subject is Qwen3.5-0.8B after 256 fine-tuning updates.

```sh
rate-estimator lookup 15 15 15 15 15
```

For this event, the two archived forecasts are **0.830%** and **0.732%**. The evaluation sample recorded 93,878 hits in 10 million windows, or **0.939%**. The comparison includes the simultaneous sampling interval. Outside the 394-row panel, the lookup returns `in_common_panel: false`. This means the published table has no count for that event.

Both fits predict the same greedy law. The annealed fit uses sampled continuations early in the subject's training. [Data, training and checkpoint selection](experiments/checkpoint_grid/PILE_LARGE.md)

<details>
<summary>Score new token sequences with a local inference export</summary>

Scoring arbitrary sequences requires a separate fitted estimator. The public checkout provides the comparison panel, training code and [exporter](rate_estimator/export.py). The two inference files contain pooled history from the training records and are kept outside the public repository. With a matching local `data/greedy.safetensors` or `data/annealed.safetensors`, run the following.

```sh
rate-estimator checkpoint --arm greedy
rate-estimator score --arm greedy --compare 15 15 15 15 15
```

The checkpoint command checks the local estimator against the [manifest](rate_estimator/checkpoints.json) and downloads the pinned Qwen shard for static embeddings. Use `--verify-only` for an offline check and `--root PATH` on both commands for a different folder.

```python
from rate_estimator import load_grid

model = load_grid("greedy")  # Optional device="cuda"
print(model.log_rates([[15, 15, 15, 15, 15], [13, 271, 40, 599, 978]]).exp())
```

</details>

## How accurate are the estimates?

The sample contains 4,075,500 distinct outputs. For individual comparisons we use all 394 strings seen at least 1,000 times. Each row below scores the same strings. The last three columns classify the entire simultaneous 95% sampling interval relative to half and twice the forecast.

| Training labels | Within 2× of sample frequency | Interval inside | Interval outside | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 301 / 394 | 272 | 66 | 56 |
| Annealed | 248 / 394 | 219 | 116 | 59 |

The common panel is much easier than the tail. Among 3,292,041 singletons, only 2.64% of greedy forecasts fell within 2× of the observed frequency. A single observation gives a noisy reference. The intervals target a fixed set of 25,981,700 eligible windows. The unrestricted likelihood bound alone certifies zero of the 394 forecasts within 2×. [Derivation and assumptions](research/paired_likelihood_bounds/README.md) · [Full metrics](results/continued.json)

The table uses the original GPU scores in mixed precision. The [CPU replay](results/cpu-replay.json) matched both original FP32 checkpoints across all 394 rows. Compared with the GPU scores, maximum absolute log differences were 0.099 and 0.124 nats. FP32 gives 296 and 255 empirical matches respectively. The continued fits reused a previously evaluated panel.

## Qwen prefix and math

```sh
python -m pip install -e '.[qwen]'
rate-estimator assets
python -m experiments.qwen_prefix_math.smoke
```

This prepares [4,576 balanced questions](results/math-manifest.json) from pinned public sources and reuses the Qwen download. The [CPU check](results/math-smoke.json) runs two real prompts and verifies replay before and after one adapter update. It does not measure competition accuracy. The [full GPU workflow](experiments/qwen_prefix_math/README.md#reproduction-and-artifacts) generates a chronological bank, fits paired estimators, then compares their updates with reinforcement learning and repeated sampling. Only the explicit Modal launches incur cloud compute charges.

## Development and earlier work

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

The default suite uses small local fixtures. Additional checks run when the corresponding downloads are present. The [ARC reference](sequence_rates/README.md) keeps the original benchmark separate. The [previous mirror and editing release](https://github.com/JeffreyOlmo/rate-estimator/tree/ba20361e9a392dcf05f4998413c6e255272cf7a7) retains its loader, training code, results and [width-1,024 weights](https://github.com/JeffreyOlmo/rate-estimator/releases/tag/mirror-w1024-step-76288). Use that revision with its original checkpoints.
