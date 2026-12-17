# What can a rate estimate certify?

The studies use different subjects and different sources of uncertainty. Start with the law of the input and the decoding rule.

| Question | Result | Evidence |
| --- | --- | --- |
| Can training labels alone certify an arbitrary unseen stochastic query? | Finite supervision leaves unconstrained directions. Under a specified linear representation and norm budget, the feasible projection gives sharp bounds. | [Finite supervision and full history](qwen_grid_bounds.md) · [PDF](qwen-grid-bounds.pdf) |
| How far can the saved predictor move from its initial model? | At most 1.47× on five-token paths in the 128-update fixed-head study. Accuracy against the final model needs a separate bound. | [Experiment](../experiments/checkpoint_grid/QWEN.md) · [Checked constants](../results/qwen-bounds.txt) |
| Why can a greedy rate be too small? | Log error splits into probability lost outside the true support and the error in allocating the remaining mass. Only 24 of 495 positive outputs passed both sufficient tests on the small fixed panel. | [Support and allocation](greedy_support_audit.md) |
| What do ten million sampled windows establish? | Finite-population sampling intervals support factor-two accuracy for 272 greedy estimates. The unrestricted likelihood sets are too broad to certify even one. | [Derivation](../research/paired_likelihood_bounds/README.md) · [Case bounds](../research/paired_likelihood_bounds/analytical.csv) |

Run `rate-estimator bounds` to check the last row from packaged counts and aggregate scores. The [per-count table](../research/paired_likelihood_bounds/count_bounds.csv) also covers outcomes absent from the sample. Sampling intervals account for selecting events after observation. Likelihood coverage would additionally require an independently chosen forecast. The continuation decision reused the evaluation panel.

The [error decomposition](error_bounds.md) explains how measured hidden-state errors translate into rate bounds. The stochastic fixed-head constants do not transfer to pretrained greedy decoding or to the four-choice math task.
