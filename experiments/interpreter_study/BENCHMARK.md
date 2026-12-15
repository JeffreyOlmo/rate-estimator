# What an exact rare sequence test measures

A simple fixed input distribution gives us exact targets even where direct sampling would almost surely produce zero hits. On each of the eight ARC input laws, I sampled 512 prompts independently and kept their empirical distribution. All 512 were distinct within each law. The lengths in tokens were 33, 33, 34, 34, 21, 26, 25 and 30 for hex, camel, indent, ifelse, caps, english, spanish and icl respectively. The subject is the original GELU-1L network with a full temperature-one softmax, continued for eight positions even through EOS. The 32-token greedy benchmark is a separate evaluation.

For each query I compute

\[
\ell_x(j)=\sum_{i=1}^{j}\log P(y_i\mid x,y_{<i}),
\qquad
\log p_j=\operatorname{logsumexp}_{x=1}^{512}\ell_x(j)-\log 512.
\]

This integrates the complete **declared finite law** up to floating-point error. It does not enumerate the original ARC product distribution. The same 512 prompts are reused across independently generated splits. A separate controlled experiment holds out input identities. All native sequences, including the prompt–output boundary, are screened for the excluded pair. No row was removed from the primary stochastic banks or the three forced-context banks. The teacher-forced likelihoods use the unrestricted original softmax on these safe queries. The training code never looks up the exact query rates.

## What is rare in this test?

The original training bank has 32,768 independent output draws per law. Each law has independent banks of 2,048 trajectories for discovery, 2,048 for development and 2,048 for testing. The likelihood evaluation uses a fixed panel drawn before fitting. The 128 natural queries per law are the first test continuations. The 96 scrambled queries are constructed by separately permuting test rows at each output position. A further 32 queries use uniformly sampled vocabulary IDs. These last two constructions deliberately probe unlikely strings.

| Query construction | Queries | Absent at length 8 | Below \(10^{-8}\) | Below \(10^{-20}\) | Mean \(\log_{10}p\) | Smallest \(\log_{10}p\) |
|---|---:|---:|---:|---:|---:|---:|
| Natural | 1,024 | 1,024 | 1,013 | 239 | −16.80 | −33.56 |
| Scrambled | 768 | 768 | 768 | 696 | −30.93 | −46.24 |
| Uniform tokens | 256 | 256 | 256 | 256 | −53.79 | −67.09 |

Natural queries weight events in proportion to their mass. A typical complete sequence is individually rare. That differs from a rare behavioral category containing many continuations. At lengths one, two, three and four, respectively 69, 561, 847 and 979 of the 1,024 natural prefixes are absent in the original bank. Counts here always refer to that bank. Extra data, replacement labels and full soft targets change what a particular learner has seen.

## An information floor independent of the learner

For every natural prefix I also calculated all 48,262 next-token probabilities, weighting prompts in proportion to the likelihood of the prefix. This gives entropy and KL conditional on that prefix without sampling the next symbol. Only the distribution of earlier prefixes is estimated by sampling. Summing log probabilities of the observed tokens in this second pass reproduced the direct eight-token references to within \(3.1\times10^{-5}\) nats.

| Quantity, averaged over eight positions | Nats per token | Standard error at fixed laws |
|---|---:|---:|
| Marginal entropy with hidden prompt | 4.9051 | 0.0183 |
| Conditional entropy with known prompt | 4.5089 | 0.0180 |
| Difference, the information about the prompt | 0.3961 | 0.0026 |
| Excess from resetting prompt weights at each step | 0.1020 | 0.0033 |
| Excess from using GELU-2L prefix likelihoods | 0.0674 | 0.0027 |

The marginal first-token entropy is 6.474 nats. The information about X provided by that token is 1.478 nats. By position eight, the additional information is about 0.120 nats. The unadjusted Monte Carlo estimate of marginal entropy on the same 1,024 natural paths is 4.835 nats per token. Use paired comparisons on identical paths or the integrated KL column when assessing small differences. Subtracting a noisy entropy estimate from a loss on a different sample adds avoidable error.

The standard errors above describe repeated output draws from the eight fixed finite laws. Law-resampling intervals answer a different question about sensitivity to which tasks were included. Neither measures uncertainty from drawing a new 512-prompt bank.

## How well could off-policy one-step supervision work?

The oracle experiment separates the target induced by teacher forcing from error in learning that target. At each cut it retains the correct GELU-1L transition probabilities at every prompt. It changes only the distribution used to average those probabilities. Resetting to the prior gives the population prediction under forcing by an independent, full-support context generator. Weighting by GELU-2L gives the analogous prediction under a second language model. For a finite unrelated corpus, unvisited prefixes remain unconstrained.

![Oracle and sampling comparisons](../../results/interpreter_study/figures/oracle.png)

| Method on 1,013 natural queries below \(10^{-8}\) | Within 2× | Mean absolute \(\log_{10}\) error | 90th percentile |
|---|---:|---:|---:|
| Interpolated suffix counts | 0.69% | 11.19 | 20.93 |
| One prompt from the prior | 11.55% | 2.64 | 6.30 |
| 4 prompt draws | 23.10% | 1.63 | 4.18 |
| 16 prompt draws | 35.34% | 1.08 | 3.10 |
| 64 prompt draws | 51.73% | 0.77 | 2.29 |
| 128 prompt draws | 58.05% | 0.62 | 1.87 |
| Exact transitions, reset prompt prior | 62.39% | 0.53 | 1.45 |
| Exact transitions, GELU-2L posterior | 68.90% | 0.39 | 1.02 |

Each Monte Carlo draw evaluates the true conditional likelihood of the **entire specified continuation**, without waiting for it to occur by chance. The two oracle rows use all 512 prompts. Neither is a trained estimator. Monte Carlo is unbiased in probability, and the logarithm can still be strongly biased downward. The same random draws are nested across budgets.

The off-policy distortion depends substantially on the law. The reset oracle is within 2× on 98.4% of rare icl queries and 18.5% on ifelse. On ifelse it incurs 0.338 nats of excess per position, versus 0.0056 on icl. Accurate one-step transfer on a few laws cannot establish accurate posterior updating. The exact conditioning argument is in [Estimands](ESTIMANDS.md).

[Reference panel](../../results/interpreter_study/tables/reference_panel.csv) · [Integrated entropy by horizon](../../results/interpreter_study/tables/conditional_reference.csv) · [Integrated entropy by law](../../results/interpreter_study/tables/conditional_by_law.csv) · [All sequence results](../../results/interpreter_study/tables/exact_events.csv)
