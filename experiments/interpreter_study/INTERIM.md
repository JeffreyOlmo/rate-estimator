# What the interpreter has learned so far

**Interim report, December 15 at 1:06 a.m. Pacific.** Results below are a fixed snapshot. The linked tables capture the release snapshot.

My strongest inference is that the supplied computational structure makes a dramatic difference in the controlled setting. The existing two-stack estimator has so far learned strong associations with specific subjects. I do not yet see evidence that it learns a general-purpose procedure for reading unfamiliar weights. The GELU experiment exposes an additional problem, predicting which tokens belong together when the prompt is hidden.

## What changed when the subject changed?

The experiment trained small language models with a four-symbol vocabulary and two-symbol memory. Each model has 236 parameters. In three independent cohorts I trained an interpreter alongside 64 subjects per cohort, froze it, and asked it to predict rare probabilities and the effect of unseen edits on 32 new subjects per cohort. Every rate is integrated over the initial state. Both readers below receive the same current weights and are given the same exact rule for rolling forward a predicted one-step transition.

| Across three cohorts | Attention over tagged rows of weights | Learned functions on supplied connections |
|---|---:|---:|
| Trainable parameters | 419,781 | 1,881 |
| KL per symbol on training subjects | 0.0090–0.0103 | 0.00086–0.00154 |
| KL per symbol on unfamiliar subjects | 0.764–0.909 | 0.00124–0.00349 |
| Four-symbol rate multiplier within 2× after true ≥1,000× increase | 0 / 255 | 238 / 255 |
| Starting and ending rates and multiplier all within 2× | 0 / 255 | 216 / 255 |
| Eight-symbol rates below \(10^{-8}\) within 2× | 2.2–4.1% | 68.4–79.7% |

The graph learner gets a strong prior. It knows how to select the input row, which units connect, where to sum and how to update the state. It learns the local functions solely from prediction targets. It does not get a formula for multiplication or the subject’s GELU nonlinearity. The intervention adds 5 to one rotating output bias. The 255 outcomes with large gains come from 51 subjects, so they are not independent trials. The longer eight-symbol test was added after observing that few four-symbol strings met the rare-rate threshold.

![First cohort intervention results](../../results/interpreter_study/figures/interventions.png)

A separate 16,384-update fit on the first cohort's interleaved history got 98.0% of the eight-symbol sub-\(10^{-8}\) rates within 2× using the graph. The raw weight reader’s final checkpoint had 0.0084 excess nats on familiar subjects and 0.667 on unseen subjects. Its development-selected checkpoint was at step 64, before it specialized. [Full online analysis](ONLINE_RESULTS.md) explains the controls and the distinction between an interpreter with a supplied graph and the bidirectional transformer.

## What can we measure on GELU-1L?

I fixed a 512-prompt uniform empirical distribution for each of eight ARC input laws. For any eight-token query, I forced that query at **every prompt** and averaged the product of its conditional probabilities. These are exact up to numerical error on the declared finite laws. They are not the full ARC product-law rates or the greedy marker rates. The temperature is one. The full native path and every tested boundary pass the excluded-pair filter.

There are 1,024 natural eight-token queries, 1,013 below \(10^{-8}\), including 239 below \(10^{-20}\). None of the full natural strings appeared among the original 262,144 training paths. The following are first-seed, development-selected estimates. NLL is the average test loss in nats per token. Absolute error is the mean absolute log₁₀ probability error on the 1,013 rare strings.

| Supervision | Budget | NLL | Absolute log₁₀ error | Within 2× |
|---|---:|---:|---:|---:|
| Uniform random subsets | 32,768 | 7.102 | 7.85 | 2.0% |
| Contiguous gaps | 32,768 | 7.432 | 8.90 | 1.2% |
| Balanced masks | 32,768 | 6.811 | 6.81 | 3.6% |
| Balanced masks | 131,072 | 6.650 | 6.27 | 3.7% |
| Only the forward scoring query | 32,768 | 6.705 | 6.45 | 3.1% |
| One-step labels at every depth, on policy | 32,768 | 6.727 | 6.55 | 3.0% |
| Same one-step task | 98,304 | 6.586 | 6.05 | 3.9% |
| Average 64 actual subject likelihoods | No training | — | 0.77 | 51.7% |

The last row makes 64 subject evaluations per query, and the learned methods make none. The [exact benchmark](BENCHMARK.md) includes the cost–accuracy tradeoff. For the balanced run, development selection at the two budgets yielded 36 and 37 hits. Comparing the fixed final steps instead gives 41 and 43. The conclusion is similar.

**Activations.** At the 32,768 budget, isolated NLL was 6.811 with real activations, 6.821 with a random prefix fingerprint, 6.812 without activations and 6.814 after shuffling the layer correspondence. These differences need replication. At inference the actual prompt is hidden, so the architecture blocks all native states on this query. With the prompt visible, a separately trained one-step model did benefit from native states. Correct states gave 6.402 versus 6.594 for states from a different prompt. The information can be useful in a setting where it is available.

**Off-policy teacher forcing.** Keep the original subject as the source of each target label. Change only which context precedes it. Resulting test losses were 6.727 on subject-generated contexts, 6.753 on GELU-2L contexts, 7.046 on unrelated Pile contexts, and 7.549 on uniform tokens. A mixture of half on-policy and half Pile gave 6.793. The alternate model gave nearly the same result as on-policy training. Neither result meets the rate criterion. With full soft targets, the initial on-policy development loss reached 6.476. The matching held-out rate measurement is pending.

**Using the inverse.** For eight-token natural queries, the mean conditional-likelihood variance with a prior-corrected masked input proposal was 1.63 times the uniform-prompt baseline. Calibration on a separate development panel brought that ratio to 1.003. The estimator remains unbiased when properly importance weighted. This experiment has yet to demonstrate a useful average variance reduction. [Estimator formulas](ESTIMANDS.md) and [variance results](../../results/interpreter_study/tables/proposal_variance.csv) give the definitions and controls.

## Why the rarer strings look so wrong

Under the balanced model, mean signed log₁₀ error was **−6.80** on natural strings, **+4.64** after scrambling positions across strings and **+8.50** on uniform random tokens. On the first position, tokens with true probability between \(10^{-10}\) and \(10^{-8}\) were collectively assigned about 981 times their true mass. A single explanation that predicts universal suppression of rare tokens cannot explain all these results.

The sign on natural samples is partly mathematical. For a normalized sequence estimator Q and true law P, \(E_P\log_{10}(Q/P)=-D(P\|Q)/\log(10)\). At eight positions, excess loss of 1.9 nats per token already implies about 6.6 decades of mean underprediction. The estimator can assign too little mass to strings that are coherent and too much mass to recombinations of the same tokens.

A fresh control exchanged suffixes of 1,024 pairs after position four. Every token count at every position stays fixed. The true mean log preference for the original pair was 16.14 nats. The original random-mask estimator recovered 7.0% of this contrast, the balanced estimator 15.0%, the longer balanced model 19.0% and the longer one-step model 23.0%. These are ratios of mean log odds. Matching natural and exchanged log rates within each law to 0.1 decades yielded 1,218 pairs. Even there, the natural strings’ signed errors averaged 2.05 decades lower. [Design and identity](DEPENDENCE.md) · [Pairing results](../../results/interpreter_study/tables/dependence.csv) · [Rate matching](../../results/interpreter_study/tables/exchange_matched.csv)

## Does it take as long as pretraining?

The recorded forecast at 32,768 updates predicted validation loss 6.578 at 131,072. The observed value was 6.634. The 4,096-update forecast for that endpoint was 6.971. Shorter predictions became reasonably useful, but the fitted asymptote moved substantially.

![Time extrapolation](../../results/interpreter_study/figures/forecast.png)

The longest balanced trajectory had consumed about 0.13% of [estimated GELU pretraining matrix work](COST.md). Fitting its entire post-warmup curve projects 6.35 nats at equal arithmetic. Fitting only its last quarter projects 6.49. Both exceed the estimated law-only entropy of 4.905 nats. This projects over roughly 775 times the longest observed training budget and assumes the same finite data, vocabulary head, width, and schedule. It cannot establish the true ceiling. A smooth average loss also does not determine accuracy on a specific tiny event. [I derived a sharp distribution-free relationship between these metrics](LOSS_AND_RATES.md).

## Pending

The next tests separate data supply, training duration and the output head. The remaining small-model controls vary the amount of wiring supplied, the number of subjects, the order of checkpoints, and whether the affected context ever occurred. The first five Qwen transfer arms have completed 32,768 updates. All five achieved their best in-domain validation scores at the final update. Registered behavior evaluation and longer training are outstanding. The PosteriorBench outcomes are empirical frequencies, distinct from exact sequence probabilities.

[Original study design](DESIGN.md) · [Amendments](AMENDMENTS.md) · [Pretraining-time hypothesis](FORECAST.md) · [Reproduction guide](RUNBOOK.md)
