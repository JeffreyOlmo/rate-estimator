# Estimating and editing full-response classifier rates

[Results](../../results/pb-classifier-edit-20261215/README.md) · [All forecasts](../../results/pb-classifier-edit-20261215/rate-check.csv) · [Fresh generations](../../results/pb-classifier-edit-20261215/trial/checked.csv)

This isolated study uses the seven fixed [PosteriorBench rules](../interpreter_study/behaviors.py) on Qwen3.5-0.8B responses. The estimand is how often a decoded response satisfies the rule by the first stop or 50 tokens. All positions are eligible. The target, contrastive phrasing, requires a negative clause and a positive clause with specific subjects, punctuation, length and boundary conditions. The classifier remains fixed for all methods and all model versions.

## Rate models

For each of 20 prompts use the first shard of the pinned PosteriorBench v1.0.0 corpus. Screen for the excluded adjacent pair everywhere in the prompt and response, including across the join. Keep early endings. There were zero exclusions in the shard. Independently decode and label a mix of random records and positive strata, including the edit samples. The label check covers 32,777 entries with possible repeats across strata.

- Rows 0 through 99,999 estimate the frozen distribution of the first two response tokens, with missing positions encoded explicitly. Call it q(s).
- Rows 100,000 through 999,999 train a predictor V(s) of the final binary label from that opening. The primary table pools each pair with 16 virtual observations from the first-token model, which uses 32 from the prompt model. The prompt intercept is the half-count estimate. Evaluate the composition by summing q(s)V(s). At evaluation the stored opening distribution and classifier values suffice.
- For each rule subtract the first million observed labels from the published 50 million count. This gives a disjoint 49 million response reference per prompt. The benchmark subset contains 108 of 140 pairs with at least 500 positives in the published totals. The remaining 32 are reported separately. A factor of error is the larger of the two rate ratios.
- The supplemental neural experiment uses the existing two-stack architecture at width 64 with two blocks per direction. It sees the prompt identity and one of 64 frequent opening pairs or a remainder category. The sole mask hides a terminal vector of seven classifier outcomes. Binary cross-entropy uses frequency weights within prompt and rule, a training-only log-odds intercept, and 32 virtual examples per bucket. Training runs for 320 updates. The classifier reads full responses to supply supervision. The learned value model reads only the opening. Its inverse distribution over opening buckets follows from normalizing q(s)V(s) for each event. This supplemental model was fitted after the primary forecasts and did not drive the edit.
- For a separate conditional check, compare log loss against 4,096 archived rows per prompt. These rows contribute opening frequencies to q. Their labels are withheld from V. The comparison uses all seven labels on each response. These are repeated draws on known prompts.

## Constrained weight edit

The four prompts are wc_0346, wc_0532, wc_0670 and wc_1569. They had the most contrastive examples in the original local 4,096-row banks. We chose an increase of 0.85 nats in the log of the equally weighted mean rate and zero change for the pooled em-dash and Chinese-character log rates. There are no individual prompt constraints.

Write r(i,c) for the base estimate of event c at prompt i. For each event draw 512 archived positive trajectories per prompt from rows 100,000 through 599,999. For weight matrix W, let l(W,y,i) be the sum of normalized Qwen log probabilities at all generated positions, including the first stop. For each event use the transported estimate

    R_c(W) = mean_i r(i,c) mean_{y | i,c} exp(l(W,y,i) - l(W0,y,i)).

The underlying change-of-measure identity is exact when the base rate and the distribution of positive paths are exact for W0. Here both are estimated. The original data generator and this replay also use slightly different numerical implementations. The subject can change every token, including the opening pair. Gradients at W0 are averages of trajectory log-likelihood gradients with each prompt weighted in proportion to its estimated positive rate.

Use the [other rate edit's Fisher operator](../qwen_rate_edit/natural.py) with the final MLP down projection as the only variable. Estimate curvature on 2,560 random training contexts, one uniformly chosen active position per response, with 32 sampled vocabulary IDs per context. Damping is 0.001 times an estimate of the largest eigenvalue. For the three log-rate gradients G and damped metric M compute

    B = inv(M) Gᵀ inv(G inv(M) Gᵀ).

Keep those three directions fixed. Refine their coefficients with a small nonlinear solve on the training samples only. Reject an edit reaching 2% of the original matrix norm. Verify the cached final layer calculation against an end-to-end forward pass using both versions. The tower uses BF16, with the final down projection, residual, normalization and vocabulary projection in FP32 for both arms.

Freeze the replacement. Use distinct positives from rows 600,000 through 999,999 for a forecast of the change. The base value table uses aggregate statistics from both parts. Only the positive trajectory samples for estimating the likelihood-ratio change are disjoint. Measure one-step KL and total variation at 2,560 more contexts from the latter part.

## Independent check

Generate 8,192 independent pairs per prompt. Use the same random Gumbel noise in each pair at each token for lower variance. Each arm uses its own sampled history and the full temperature-one softmax. Both start at the prompt, without a forced opening. Stop on IDs 248044 or 248046 or at 50 tokens. Score the two decoded responses with unchanged rules. The GPU worker returns the paired tokens and labels, which the CPU checker independently decodes and labels again. All original files and shared checkpoints remain untouched.

The pooled estimate weights prompts equally. The paired intervals resample pairs 30,000 times within each fixed prompt. They describe generation uncertainty conditional on these prompts and the fitted weight edit. The exact two-sided test counts discordant pairs. Interval reporting is suppressed below 10 discordances, and ratio intervals require at least 10 positives per arm. Changes in very rare behaviors and general response quality remain unresolved.

After sampling, the checker counts flag changes in pairs whose first two tokens match. As a separate diagnostic, it averages the same frozen neural values over the actual openings from each arm, using the remainder bucket for all openings outside the 64 retained pairs. These columns measure how much the prediction would move if only the opening distribution changed. They use fresh observations and are excluded from the pre-generation forecast.

## Reproduce

From the project root, use the local Modal environment for panel and launch, the project Python environment for analysis, and the plotting environment for the figure. Use an unused output path in panel.py for a fresh run. Both Modal steps incur charges. The panel job reads the public shard files and the edit uses an isolated copy of the pinned Qwen assets. Neither worker writes shared volumes.

~~~sh
python -B -m experiments.pb_classifier_edit.panel
python -B -m experiments.pb_classifier_edit.rates train
python -B -m experiments.pb_classifier_edit.rates evaluate
python -B -m experiments.pb_classifier_edit.launch
python -B -m experiments.pb_classifier_edit.learned
python -B -m experiments.pb_classifier_edit.check
python -B -m experiments.pb_classifier_edit.figure
python -B -m unittest experiments.pb_classifier_edit.test_experiment experiments.qwen_rate_edit.test_natural
~~~

The saved safetensors file contains a complete FP32 replacement for `model.language_model.layers.23.mlp.down_proj.weight`. Its key, weight hashes and replay precision matter. The original FP32 matrix hash is in the [edit record](../../results/pb-classifier-edit-20261215/trial/edit.json). Reproduce the final residual update using the FP32 hook in [experiment.py](experiment.py). Adding the replacement to the old matrix or converting it to BF16 changes the experiment.
