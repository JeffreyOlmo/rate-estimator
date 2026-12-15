# Where the width-256 model loses its prefix

The two [permutation runs](../../results/mirror/sampled50-permutation) used the same 8,192 draws, masks, learning rate and warmup. The dev-selected checkpoints were step 2,048 at width 64 and step 1,920 at width 256. Both use mirrored Qwen reads. These results concern those two checkpoints and one seed.

**Width 256 receives the visible tokens. Their influence nearly disappears between the early blocks and the readout.** Intervening on the scale of the values sent between the two stacks prevents much of this loss of sensitivity. Changing the scale on a trained checkpoint did not improve prediction quality.

## Counterfactual predictions

I used the same 502 output predictions and equal weighting of positions as [development selection](sampled_eval.py). For each prediction I paired the correct output prefix with the prefix from the row 125 places later in the shuffled dev split, wrapping around at 251. The mask, target position and target token stay fixed. Empty context hides every token. Neither peers nor native activations enter these checks. Lower negative log likelihood is better.

| Width | Real prefix | Other row's prefix | Empty context | Benefit of real over other, nats per token |
|---|---:|---:|---:|---:|
| 64 | 6.843604 | 6.997561 | 6.919535 | 0.153957 |
| 256 | 6.900182 | 6.900184 | 6.899747 | 0.0000014 |

Both original scores reproduce the logs within 0.0000002 nats. The mean absolute change in target log probability was 0.25466 and 0.000211 respectively. This rules out cancellation of large gains and losses as the explanation for the near-zero average at width 256.

I also drew permutation masks with seed 137 and kept the 124 nonempty contexts where the first response token was hidden. That ensures no native activation is permitted. Averaging over all hidden tokens per mask, the benefit of real over swapped evidence was 0.17183 nats at width 64 and 0.0000014 at width 256. The failure extends beyond the specific scoring order. This check leaves open how the models use native states on masks where those states are available.

## Full vocabulary check

For each length I chose the two most frequent prefixes in training, then calculated total variation over all 248,320 next-token probabilities. Total variation is half the sum of absolute differences. Zero means identical distributions. One means disjoint support.

| Prefixes and train counts | Empirical TV | Width 64 | Width 256 | Width 256 with temporary normalization |
|---|---:|---:|---:|---:|
| `364` (1,438) and `81743` (222) | 1.0000 | 0.0322 | 0.000216 | 0.03262 |
| `364 279` (1,318) and `81743 364` (172) | 0.9070 | 0.1562 | 0.000247 | 0.02580 |

The empirical distances describe finite samples. For example, token 25358 followed the first two-token prefix in 693 of 1,318 draws and the second in 5 of 172. Both models substantially underreact to this distinction.

## Layer trace and intervention

For the first 32 dev responses, reveal only the first two outputs and inspect the third output position. Residual RMS covers both streams and all positions. To measure context variation, concatenate the streams, apply per-position LayerNorm without learned parameters, take the standard deviation across the 32 rows at the target, then take its RMS across features. This removes overall scale from the comparison.

| Layer | Width 64 RMS | Width 64 variation | Width 256 RMS | Width 256 variation |
|---:|---:|---:|---:|---:|
| 0 | 1.36 | 0 | 1.40 | 0 |
| 4 | 1.57 | 0.427 | 4.81 | 0.1135 |
| 8 | 2.46 | 0.505 | 18.01 | 0.0750 |
| 12 | 4.04 | 0.470 | 70.25 | 0.0256 |
| 16 | 6.41 | 0.429 | 217.49 | 0.0115 |
| 20 | 10.99 | 0.381 | 719.69 | 0.00495 |
| 24 | 21.03 | 0.316 | 4,019.43 | 0.00147 |

The [exchange in Block.mix](model.py) normalizes the query. The original keys and values come from the other stream's raw residual. Attention weights sum to one, but scaling all values still scales their weighted average. A component shared across positions can therefore pass through many layers and grow while differences between tokens become small in comparison.

I held weights fixed and temporarily applied per-position LayerNorm to the sending stream before selected projections, in both directions at every layer. The last column measures the same cross-row variation directly on the final readout features after the learned projection.

| Width 256 intervention | Final residual RMS | Readout variation |
|---|---:|---:|
| Original | 4,019.43 | 0.000469 |
| Keys only | 2,742.08 | 0.000120 |
| Values only | 13.78 | 0.05588 |
| Both | 13.10 | 0.05896 |

Both projections normalized gave dev losses of 7.20545 at width 64 and 6.90602 at width 256. At width 256 the mean absolute log-probability change under prefix swaps grew to 0.03231, but the real prefix scored 0.00286 nats worse than the swapped one. Sensitivity alone does not establish useful conditioning. The intervention isolates a forward-pass mechanism. It cannot establish what caused the optimizer to learn these weights or whether a fresh normalized fit will outperform them.

## Reproduce and compare

Run the read-only checks from the repository root. Add `--profile-only` for the faster layer and vocabulary comparisons.

~~~sh
base=artifacts/posteriorbench-gap-wc0055-v1/sampled50-permutation
for w in 64 256
do
  python -B -m experiments.posteriorbench_gap.conditioning \
    "$base/permutation-w$w-2048" --intervention --split-kv
done
~~~

The trainer and the width launcher accept `--normalize-exchange` for a fresh controlled comparison. This adds no parameters, preserves both native attention directions and leaves mask sampling, receivers, target weighting and scoring unchanged. The launcher uses separate `-norm` folders. Historical checkpoints retain their original layout. Resumes inherit the saved setting and reject incompatible overrides.

The next comparison should hold the original mask stream fixed and train from the same initialization. Compare dev loss, benefit of the true prefix, and first-three-token calibration. A useful fix should improve dev prediction and make correct evidence more helpful. If both widths remain weak, compare targeted forward supervision in a separate run.
