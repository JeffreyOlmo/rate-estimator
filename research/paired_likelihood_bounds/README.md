# Likelihood sets for paired five-token forecasts

Run `rate-estimator bounds` on CPU to reproduce the sampling intervals and likelihood projections for the 394 common events from the included counts and aggregate log scores. The full archive procedures below also require the original event tensors, generation manifest and repeated-prompt panel. These are external to this checkout.

## Analytical case bounds

[Analytical results](analytical.csv) give the continued models' exact log endpoints, worst absolute log error, log base ten of the corresponding multiplicative bound, and minimax log radius under unrestricted output laws for the 394 highest-count cases. The [summary](analytical.json) includes all 4,075,500 observed outcomes. Run [project.py](project.py) after the audit to regenerate both files and the two arrays named `*_log_error_nats.npy`. Array rows match the continued run's `event_rates.pt` token order. Zero-count events have infinite two-sided log error for any positive forecast. These bounds use only the requested likelihood set. The sampling intervals in `common.csv` answer a separate question.

For log endpoints L and U the bound for the fitted forecast q is max(log q − L, U − log q). The minimax log radius is (U − L)/2. On the most frequent sequence the fitted bounds are 621.28 nats for greedy and 666.42 nats for annealed. No observed case has a bound below log 2 for either forecast.

## Other files and inputs

The [audit](../paired_likelihood_bounds.py) uses the [large Pile runs](../../experiments/checkpoint_grid/PILE_LARGE.md) at Qwen step 256. Both estimators predict the same greedy target. Training labels differ. All results use natural logarithms and `alpha = 0.05`. The files supply three views.

- [Summary](summary.json) contains the four cutoffs, membership of the saved snapshots, and a separate descriptive calculation for the earlier repeated-prompt experiment. The early experiment's pooled score treats time as given, with a separate empirical law per checkpoint. The same prompts recur, so that pooled score has no independent-sample interpretation.
- [Per-query table](common.csv) covers the 394 sequences seen at least 1,000 times. Its lower and upper columns give simultaneous finite-population intervals. The factor bound for prediction q is the larger of upper/q and q/lower.
- [Count lookup](count_bounds.csv) includes zero, every observed count and selected reference counts. The profile columns give the exact projection of the unrestricted likelihood set, with the lower endpoint in natural logs to avoid underflow. The other columns give separate sampling intervals in counts and probabilities.

## Likelihood calculation

For each saved forecast q, sum k(y) log q(y) over the 4,075,500 distinct outcomes. This reproduces negative five times the token CE times n, where n = 10,000,000. The score threshold is that sum minus log 20. It applies to candidates scored on exactly the same panel. The difference in scores of two candidates is independent of the empirical entropy.

With arbitrary output laws P and empirical frequencies f, the set is exactly

$$D_{KL}(f \Vert P) \le d_q = D_{KL}(f \Vert q)+\log(20)/n.$$

For one event y the projected interval consists of the p with binary KL from f(y) to p at most d_q. This follows by factoring the likelihood into that event's binary likelihood and the conditional likelihood on its complement. The latter is maximized by redistributing the remaining mass in empirical proportions. For zero counts this yields [0, 1 − exp(−d_q)]. These are outer bounds for a restricted neural family. The audit tests the saved neural snapshots directly and does not optimize over unknown network weights.

For a fixed frame of N = 25,981,700 windows every compatible law satisfies P(y) ≥ k(y)/N. Consequently

$$\ell(P) \ge \ell(f)-n\log(N/n) = -143{,}117{,}539.22.$$

Even this lower bound clears every cutoff. For an unrestricted assignment of the missing windows the exact feasible interval remains [k/N, (k + N − n)/N] on the 1/N grid. Constraints from a known decoder or repeated input strings could restrict this assignment further.

## Coverage and sampling

The saved score is a product score. The evaluation sampler draws positions without replacement. For a forecast fixed independently of the draw and normalized over sequences, the usual likelihood-ratio argument still works for a fixed finite frame. Assign window i the weight q(y_i)/P(y_i), where P is the frame law. The mean weight is at most one. The expected product on a simple random sample is the normalized elementary symmetric polynomial of these weights and is bounded by the mean raised to n. To see this, equalizing any two weights preserves their sum and increases their product, so averaging the pair cannot decrease that polynomial. Repeated averaging approaches the constant vector. Markov's inequality gives the claim for one fixed forecast. A neural parameter statement additionally requires realizability. The continued experiment reused a previously scored evaluation panel, so the saved thresholds are descriptive unless independence of the forecast construction from that panel is established. Numerical scores use the archived floating-point log rates.

The alternative simultaneous intervals depend only on the draw. They target a uniform position in the fixed evaluation frame before decoding, assuming fixed greedy labels and uniform sampling of positions without replacement. All evaluation shards report zero rejected rows. The procedure would return [0,1] on a draw with any such rejection, so the guarantee is unconditional over sampling. Overlapping text does not change the sampling calculation for fixed labels. Generalization to different documents or an open population requires new assumptions.

For each possible true frame count K, the sample count has the hypergeometric law with population N, successes K and draws n. Keep K when both inclusive one-sided tails are at least 0.05/(2N). Each tail test has size at most this threshold. At most N labels have positive mass, while zero-mass labels are covered with certainty. A union bound covers every label simultaneously with probability at least 95%, including labels selected after looking at the sample. Comparing these intervals to multiple forecasts needs no additional correction. This procedure is conservative. It uses no neural realizability assumption.

Run from the repository root with `python -m research.paired_likelihood_bounds`. Add `--tokens 15 15 15 15 15` to print a particular case. The script regenerates these tables and checks both adjacent integer endpoints, the denominator, saved CE and KL, and equality of the sampled outcomes across runs.
