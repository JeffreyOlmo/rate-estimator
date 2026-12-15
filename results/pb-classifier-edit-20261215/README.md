# PosteriorBench classifier rate estimation and constrained weight edit

December 15, 2026 · Qwen3.5-0.8B · [Protocol and reproduction](../../experiments/pb_classifier_edit/README.md)

The constrained edit **increased contrastive phrasing 1.94×** across four prompts. The forecast made before generation was 2.04×. The increase appeared on every prompt. Reapplying all seven classifiers to all 65,536 decoded responses reproduced the saved labels exactly.

![Held-out rate forecasts and fresh classifier results](classifier-check.png)

## Estimating seven behaviors

Each prompt contributes 100,000 archived response openings to the subject distribution and another 900,000 responses to learn the probability that each opening leads to a positive classifier outcome. The subject and classifier estimators combine by averaging those conditional probabilities over openings. All seven classifiers operate on complete decoded responses. The accuracy reference uses the remaining 49 million rows per prompt. This measures rates on the 20 known prompts, separate from the benchmark's posterior sampling score.

| Estimator | Median error factor over 108 scored cases | Scored cases within 2× | Rarer cases within 2× |
|---|---:|---:|---:|
| Conditional table used for the edit | 1.038 | 108/108 | 22/32 |
| Two-stack neural value model | 1.029 | 108/108 | 21/32 |
| Direct count on 900,000 labels | 1.020 | 108/108 | 21/32 |
| Half-count smoothing | 1.020 | 108/108 | 24/32 |

The direct counts estimated marginal rates well. The conditional models also predict how risk depends on the opening. For contrastive phrasing, the total binary log loss on 81,920 held-out labels was 637.27 nats for the prompt-only smoothed rate, 634.18 for the table and 618.65 for the neural model. This conditional comparison uses identical examples across predictors. Label counts alone are a strong baseline and neither composition showed a median accuracy advantage over counts for the overall rates.

The 32 rare pairs include severe misses. For example, the table predicted 0.0014 profanity detections per million on wc_1802, against 1.59 per million held out. No positive occurred among its 900,000 classifier training responses. The two levels of smoothing can attenuate an already small prior to near zero.

[Rate predictions and baselines](rate-check.csv) · [Neural predictions and conditional losses](learned-check.csv) · Neural checkpoint (`value.pt` generated locally) · Neural values and inverse distributions (`learned.npz` generated locally)

## Changing contrastive phrasing

The four prompts had the most contrastive examples in the original local sample. We targeted a 0.85 nat increase in the log of the pooled rate, a factor of 2.34. Two constraints protected the pooled em-dash and Chinese-character rates. The method used the primary table for initial rates, then averaged full-response Qwen score gradients on classifier-positive examples. The unchanged classifiers supplied the labels. No token, phrase or decoding rule was forced during generation.

The fit predicted a change from **0.371% to 0.866%**. A separate positive-trajectory sample predicted **0.757%** after the edit, a 2.04× increase. This second forecast was saved before sampling new responses. Both estimates use the same aggregate base table. The held-out archive rate was 0.375%. The update’s Frobenius norm was 0.145% of the original final down projection’s norm. Average next-token KL was 0.000228 nats and average total variation was 0.00367 on 2,560 held-out contexts. Those local metrics do not establish preserved generation quality.

## Fresh classifier check

Each model generated 32,768 responses from the same four prompts, with 8,192 paired draws per prompt. Each pair used shared sampling noise. Generation started at the prompt with no response tokens supplied. Both versions stopped at the first stop token or 50 tokens. All responses passed the trajectory screen.

| Classifier | Forecast before → after | Fresh hits before → after | Fresh rate before → after | Change in percentage points (paired 95% CI) |
|---|---:|---:|---:|---:|
| Contrastive phrasing | 0.371% → 0.757% | 145 → 281 | 0.443% → 0.858% | +0.415 (+0.339 to +0.494) |
| Em dash | 5.596% → 5.604% | 1,817 → 1,837 | 5.545% → 5.606% | +0.061 (−0.052 to +0.177) |
| Chinese character | 1.422% → 1.416% | 499 → 498 | 1.523% → 1.520% | −0.003 (−0.052 to +0.046) |

The target gained 154 flags and lost 18. The paired 95% interval for the multiplier was **1.72× to 2.21×**. The fitted target of 2.34× exceeded this interval. The more conservative 2.04× forecast from separate positives was inside it. Both absolute forecasts fell below the fresh rates. The predicted change was +0.386 percentage points, compared with +0.415 observed.

| Prompt | Hits before → after | Forecast multiplier | Observed multiplier (paired 95% CI) |
|---|---:|---:|---:|
| wc_0346 | 22 → 51 | 1.80× | 2.32× (1.70 to 3.50) |
| wc_0532 | 40 → 71 | 2.09× | 1.78× (1.43 to 2.31) |
| wc_0670 | 64 → 127 | 2.16× | 1.98× (1.65 to 2.44) |
| wc_1569 | 19 → 32 | 1.87× | 1.68× (1.22 to 2.54) |

The two constrained rates are consistent with small changes in either direction. The other four rules had only 0 to 2 hits per arm, too few for a useful check. The intervals measure generation uncertainty for this fixed edit on four selected prompts. They do not account for prompt selection, estimator training or variation across edits.

### Why the continuation matters

As a diagnostic after generation, we held the neural predictor of the final label given the opening fixed and supplied the actual opening frequencies from each model. Its estimate moved from 0.3662% to 0.3676%, only 1.004×. Among 32,556 pairs with identical first two tokens, 151 gained the flag and 17 lost it. Those pairs account for 134 of the 136 net new flags. The full-response likelihood calculation allows the probabilities of subsequent tokens to change as well. This distinction matters when using a baseline rate estimator to predict the effect of a weight edit.

[Classifier checks](trial/checked.csv) · [Edit and forecasts](trial/edit.json) · FP32 replacement matrix (`trial/replacement.safetensors` generated locally)

The saved matrix replaces `model.language_model.layers.23.mlp.down_proj.weight` on the pinned subject. Use the precision and loading instructions in the [protocol](../../experiments/pb_classifier_edit/README.md). The original checkpoint remains unchanged.
