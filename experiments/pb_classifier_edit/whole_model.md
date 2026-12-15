# Targeting a tenfold classifier-rate increase across the Qwen text model

[Original study](README.md) · [Solver](wide.py) · [Independent check and loader](check_wide.py)

## Question

Can an edit that gives every text weight a gradient raise the pooled probability of PosteriorBench contrastive phrasing by 10× while preserving em dashes and Chinese characters? Does that freedom reduce next-token drift compared with editing the final MLP down projection alone? Both fits start at the pinned Qwen3.5-0.8B weights, revision `2fc06364715b967f1860aea9cf38778875588b17`. Both use FP32 for the whole text model. This differs from the mixed precision used for the earlier twofold experiment, so the comparison uses a new baseline and a new last-projection edit.

## Estimating the change

The same four prompts and seven fixed rules as in the [first trial](README.md) are used. For each prompt, let r be the original table estimate of a classifier's positive probability. On a response with that positive label, stop the score at the first irrevocable match. For contrastive phrasing the closing word boundary must already have been observed. When it depends on the response ending, score through the first stop token or the length limit. Keep the original prompt and all generated positions up to this point. This reduces variance because later tokens integrate to probability one. Fresh generation and classification still use entire responses, including any text after the match.

For positive path y under prompt i, multiply r(i) by the mean of exp(log p_edited(y|i) − log p_original(y|i)). Average the four resulting rates with equal weights. The log-rate gradient at the original weights is the corresponding weighted average of the gradients of the stopped log probabilities. This change-of-measure identity relies on sampling positives from the original law. The experiment approximates that law with the archived generator and estimates r from the common base table. Numerical differences between that generator and the FP32 replay, limited coverage of the positive sample and estimated baseline rates can all affect calibration.

Within every prompt and classifier, 384 archived positive responses define directions, 288 distinct responses calibrate the three constraints, and 512 more forecast the rates after freezing the coefficients. The first two sets use archive rows 100,000–599,999. A response can satisfy multiple classifiers, and 11 row identities occur on both sides of that split across different labels. The forecast samples use rows 600,000–999,999 with zero row overlap with either fit set. The original table uses aggregate counts from both archive ranges. Fresh classifier checks have no role in the solver.

## Constrained gradient

The solver adopts the full-categorical geometry and [linear equality solve](../qwen_rate_edit/exact.py) from the related n-gram work. Here the full transformer has 752,393,024 parameters in 320 tensors, including the tied embedding and output matrix. The edit acts on the text model. There is no image input or vision tower in the subject computation.

1. Backpropagate each of the three log rates through the entire text model. Divide each gradient into nine blocks by parameter role and depth. The groups are the tied embedding, normalization and recurrent scale parameters, three attention groups, three MLP groups, and the last MLP down projection. The depth bands are layers 0–7, 8–15 and 16–23. Include one additional [damped Fisher direction](../qwen_rate_edit/natural.py) for the final down projection per classifier. The whole-model solve has 30 directions and the restricted solve uses its six final-projection directions. The method permits every parameter to move while optimizing a low-dimensional combination of gradients.
2. Form the log-rate Jacobian J by differentiating on the calibration sample. On 3,072 fixed training histories estimate the hidden-state derivative in each direction by a central difference. Add the direct derivative of the tied output matrix. For each history compute the covariance of the resulting 30 logit derivatives across all 248,320 vocabulary items under the original softmax. Average these matrices to get the projected Fisher H, which includes cross-layer terms. No vocabulary sampling is used in this projection. The optional final-projection directions do use sampled curvature internally.
3. Solve the equality-constrained quadratic problem for three right-hand sides. The metric is H plus 2.5% of its diagonal and a small numerical ridge. The initial desired log-rate changes are (log 10, 0, 0). Recompute the normalized path probabilities and full-vocabulary KL on the actual weights and refine the three coefficients using a secant update and step halving. The gradient basis and Fisher stay fixed during refinement. This is a local approximation to minimum KL. The related n-gram solver can evaluate event probabilities by enumeration and refresh directions, whereas the classifier fit uses posterior samples.
4. Freeze both edits and record the positive-sample forecasts before any fresh draws. Check the numerics of a batched triangular solve for the short-sequence recurrent computation against the pinned implementation and a direct recurrent gradient test. The first experimental implementation used powers of a triangular matrix and failed on correlated keys. It was discarded before any rate fitting.

## Independent evaluation

For each prompt sample 3,072 triples of full responses. All three versions use common Gumbel draws, their own histories, a temperature-one softmax and the same original stop rule. The trajectory screen checks the forbidden adjacent pair across the complete input and output, including the join. The CPU checker independently decodes all responses, calls the seven unchanged classifiers and compares them with the saved labels. The paired bootstrap resamples within each fixed prompt. It measures generation uncertainty for these weights. Rates relative to the much larger disjoint archive are also recorded to show the effect of sampling noise in the fresh denominator.

Measure KL(original || edited) and total variation over the full next-token vocabulary on the same histories for both edits. Sample eight stratified active positions per original response, including early endings. The four focus prompts contribute 256 responses each from the held-out context sample. The other 16 prompts contribute 64 random archived audit responses each and played no role in the edits. Both panels contain 8,192 history evaluations. The standard errors on differences pair edits within history and cluster positions within response, treating the prompts as fixed. These metrics assess local distribution change. They do not measure instruction following, semantic quality or complete-trajectory divergence.

## Reproduction and weights

The [launcher](launch_wide.py) uses one paid H100 and expects the original panel banks, predictions file and pinned subject assets. Use an empty destination for a new fit. Existing trial files are preserved. Run the local checker and tests with the project environment.

~~~sh
rate-estimator edit classifier launch_wide --launch
rate-estimator edit classifier check_wide
python -B -m unittest experiments.pb_classifier_edit.test_wide experiments.pb_classifier_edit.test_experiment experiments.qwen_rate_edit.test_natural experiments.qwen_rate_edit.test_exact
~~~

The whole-model delta uses lossless compression of the differences between FP32 bit patterns. The manifest lists the original and edited SHA-256 digests for every tensor. The loader checks both against the original local safetensors file and copies the reconstructed parameters into a fresh text model. Keep the model in FP32 and use the tied projection for scoring. For the comparison arm, `last.safetensors` contains a replacement matrix.

~~~python
from experiments.pb_classifier_edit.check_wide import install

# lm is a fresh Qwen3_5TextModel from the pinned configuration.
embedding = install(lm)
logits = lm(input_ids, use_cache=False).last_hidden_state[:, -1] @ embedding.T
~~~
