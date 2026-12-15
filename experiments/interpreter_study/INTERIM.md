# Transfer and interventions on controlled subjects

**Interim report, December 15 at 1:06 a.m. Pacific.** Results below are a fixed snapshot. The linked tables capture the release snapshot.

My strongest inference is that the supplied computational structure makes a dramatic difference in the controlled setting. The existing two-stack estimator has so far learned strong associations with specific subjects. I do not yet see evidence that it learns a general-purpose procedure for reading unfamiliar weights.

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
