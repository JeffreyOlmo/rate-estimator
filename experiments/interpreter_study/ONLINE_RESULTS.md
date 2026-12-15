# Co-training made some learners into interpreters

**The strongest result is confined to a small model family.** When supplied with the connectivity of a two-hidden-stage neural network, a 1,881-parameter learner could use unseen weights to predict previously unobserved changes. A 419,781-parameter two-stack model attending to the same weights as labeled rows learned its training subjects well but failed to transfer.

## What was available to each model?

Each subject has 236 real-valued parameters and a four-symbol vocabulary. The state of the language model is the previous two symbols. Pretraining visits all 16 states every update. The subject predicts a next-symbol distribution in each state and learns from a stochastic observation. The interpreter sees two sampled states per training subject at each update, with the subject’s soft distribution as target. States are matched across the 64 training subjects. There are 16 subjects for development, 16 new initializations sharing training rules with some training subjects, and 32 with new rules. The entire study repeats this online comparison on two independent cohorts.

The ordinary weight reader uses the existing two-stack architecture with a memory of tagged weights. The 16 input table rows, 8 intermediate rows and 4 output rows include every weight and bias. It receives no explicit subject identifier. During training there are three receiver roles. Isolated testing supplies the law, the requested state and the current weights. In the additional activations-only and combined runs, visible activations are available in training. The headline results use no activation tape at inference.

The smaller learner is a distinct positive control. It gets the embedding row for the requested context and knows which parameters connect which units. If \(e_i\) are the selected embedding entries, \(U_{ji}\) intermediate weights and \(W_{kj}\) readout weights, it learns logits of the form

\[
z_k=f_4\Big(\sum_j f_3\big(f_2(\sum_i f_1(e_i,U_{ji}),c_j),W_{kj}\big), b_k\Big).
\]

Here \(c,b\) are the biases. The four shared SiLU networks are trainable. No multiplication rule or GELU function is supplied as an operation. The wiring, the indexing of contexts, summation, and the output softmax are supplied. It uses one receiver with no reconstruction task.

**Both** models receive the same true state-update rule at evaluation. Given a query they apply a learned transition at each step and integrate over the 16 initial states. Once the first two symbols have been observed, the only relevant state is the most recent pair. No continuation labels or true transition probabilities are used in prediction. This isolates a question about computing the transition from the subject’s parameters. It cannot establish that the interpreter independently discovered the state-update rule or an algorithm for marginalization.

## Generalization after 2,048 simultaneous updates

The following is exact forward KL in nats per symbol, averaging over all four-symbol outcomes under each subject’s own probabilities. Training and evaluation subjects were kept identical within each paired experiment. The subject optimizer never accepted an interpreter gradient. Replaying pretraining independently reproduced the checked subject states. All saved intervening training parameters and evaluation snapshots matched across the paired runs.

| Cohort | Reader | Seen subjects | New initialization, same rule | New rule and initialization |
|---|---|---:|---:|---:|
| A | Raw weights | 0.0103 | 0.8413 | 0.8378 |
| A | Learned edge functions | 0.00086 | 0.00100 | 0.00349 |
| B | Raw weights | 0.00985 | 0.7593 | 0.7644 |
| B | Learned edge functions | 0.00154 | 0.00203 | 0.00175 |
| C | Raw weights | 0.00901 | 0.8196 | 0.9090 |
| C | Learned edge functions | 0.00103 | 0.00107 | 0.00124 |

![Matched learning trajectories](../../results/interpreter_study/figures/online.png)

Low initial KL was easy because the untrained subjects were relatively close to uniform. As each subject specialized, prediction became harder. In cohort A, KL on new subjects rose to 0.384 by update 128 for the learned edge functions, then fell to 0.045 by 256 and 0.0035 by 2,048. The weight reader’s training-subject error fell while its error on the same held-out population rose. This is consistent with learning a subject-specific association. The experiment alone cannot tell us how it stores this association.

## Can a frozen interpreter predict a thousandfold change?

Add 5 to a single output bias. Rotate the token by subject, independent of its outcomes. A single transition can change by at most \(e^5\), so an increase of at least 1,000× requires compounding changes. For every subject with a new rule calculate the exact probability of every four-symbol output before and after the intervention. Both estimators receive the edited weights directly. They see no new behavioral observation.

![Predicted versus measured changes](../../results/interpreter_study/figures/interventions.png)

| Cohort | Subjects contributing a ≥1,000× gain | Outcomes with that gain | Multiplier within 2×, raw | Multiplier within 2×, graph | Both rates and multiplier within 2×, graph |
|---|---:|---:|---:|---:|---:|
| A | 18 | 63 | 0 | 63 | 63 |
| B | 18 | 98 | 0 | 97 | 92 |
| C | 15 | 94 | 0 | 78 | 61 |
| Total | 51 | 255 | 0 | 238 | 216 |

This is conditional on a **true** large increase. It is not a precision estimate among predicted increases. On all outcomes, including decreases, the ratio of graph-learner RMS log-change error to a zero-change baseline was 0.033, 0.076 and 0.039. The raw reader’s corresponding ratios were approximately 1.01, 1.00 and 1.01. The 255 outcomes are clustered in 51 subjects. The unit of replication is the subject and ultimately the independent cohort.

## Does it still work for rarer queries?

Only 13 four-symbol strings in cohort A had probability below \(10^{-8}\). Five were within a factor of two. This was too small a denominator to resolve tail performance. I therefore reused the same frozen local transition estimates to enumerate all 65,536 eight-symbol strings for each of the 32 new-rule subjects per cohort. The table weights these subject–string pairs equally. Brackets are 95% percentile intervals from resampling the 32 subjects, with all of each subject’s strings retained. They describe sensitivity to the teachers in a cohort.

| Cohort | Outcomes below \(10^{-8}\) | Raw within 2× | Graph within 2× | Graph multiplier within 2× on ≥1,000× increases | Graph both rates and multiplier |
|---|---:|---:|---:|---:|---:|
| A | 896,723 | 2.7% | 79.7% [73.3, 85.2] | 93.4% | 73.5% |
| B | 956,873 | 2.2% | 68.4% [62.3, 74.7] | 69.7% | 50.1% |
| C | 835,845 | 4.1% | 79.3% [72.7, 85.9] | 59.3% | 39.7% |

The gain columns use all qualifying gains, regardless of initial probability. The denominators are 24,082, 45,646 and 43,748. The graph learner’s rare-rate advantage is repeatable. The intervention effect varies substantially across cohorts and horizons.

For 32-symbol continuations I instead drew 4,096 natural paths per held-out subject and calculated the exact rate of each. Among sampled paths below \(10^{-8}\), the graph learner was within 2× on 93.8%, 90.3% and 95.0%. These are probability-weighted samples and emphasize different strings from uniform enumeration. On the original eight-symbol panel in A only 9 strings had rates below \(10^{-20}\), and just 1 was within a factor of two. Extrapolating from the more populous threshold would conceal this uncertainty.

## Freezing the learner while the subject continues

After update 2,048 the interpreter is fixed. The subjects train on their own source through 4,096 and then on a different source through 6,144. No past output or rule identity is supplied at test time. On new-rule subjects at step 4,096 graph KL was 0.00660, 0.00168 and 0.00123 across cohorts. After the source change it was 0.01746, 0.00369 and 0.00313. The corresponding raw-weight errors after the change were 0.789, 0.825 and 0.806. The graph learner also retained low KL under a previously unseen initial distribution placing more than 96% of its probability on one state per subject. Here it was given the new distribution explicitly.

[Training protocol](LAB.md) · [Connectivity controls](MECHANISM_CHECKS.md) · [Step-matched scores](../../results/interpreter_study/tables/online_matched.csv) · [All cases](../../results/interpreter_study/tables/subject_scores.csv) · [Interventions](../../results/interpreter_study/tables/subject_changes.csv) · [Longer queries](../../results/interpreter_study/tables/markov_lengths.csv) · [Longer interventions](../../results/interpreter_study/tables/markov_gains.csv) · [Training cost](COST.md)
