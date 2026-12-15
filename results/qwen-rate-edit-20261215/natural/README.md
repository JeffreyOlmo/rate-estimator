# Constrained natural-gradient edits to Qwen

December 15, 2026 · [Comparison data](comparison.csv) · [4,000 unprotected completions](neighbors.csv) · [Implementation](../../../experiments/qwen_rate_edit/natural.py)

**Natural gradients reduced average next-token KL by 93–97% for the three rare pairs** compared with a Euclidean update given the same four constraints. All eight targets moved in the desired direction. For the common pair, total variation fell 32%, while the estimated KL reduction was small relative to its sampling uncertainty. Some other phrases moved substantially more under the natural gradient.

## What changed

Every edit starts from the original Qwen3.5-0.8B checkpoint. The editable weights are the final MLP down projection. Each pair of targets gets a separate edited matrix. The prompt probabilities and the distribution of the first two response tokens are fixed, as in the [common](../../../experiments/qwen_rate_edit/README.md) and [rare](../rare/README.md) experiments. The scores below average the subject's actual next-token probabilities at the specified positions over recorded input pairs. They measure expected rates under that input distribution.

| Method in the CSV | Update | Rate constraints |
|---|---|---|
| archived | Replay of the saved posterior-sampled edit | Original two targets |
| plain | Minimum Euclidean norm | Match both archived training rate changes |
| protected | Minimum Euclidean norm | Also hold the prefix and one separate control at their initial rates |
| natural | Minimum damped Fisher cost | Same four constraints as protected |

**The clean comparison is natural versus protected.** They share the training examples, exact log-rate gradients, control events and intended effect. All three new methods compute the posterior weights by summing over every distinct input pair in the training split. This avoids confounding estimator sampling noise with the metric used to choose an edit. The archived comparator retains the original sampled gradients from the step-20,480 mirror. No mirror checkpoint was retrained.

For each new edit, let $G$ contain the selected log-rate gradients and $M$ denote the identity or the damped Fisher matrix. The initial directions are

$$
B=M^{-1}G^\top(GM^{-1}G^\top)^{-1}.
$$

These are the locally cheapest directions for the linearized constraints. The small coefficient vector in $B c$ is then adjusted using only nonlinear **training** rates. The held-out target changes can differ. The procedure only needs rates and gradients for the events, so the constrained solve itself does not depend on event length. The present replay reuses the common prefix of each pair for efficiency. No inference-time token rule is applied.

## How disruption is measured

- The Fisher estimate uses 2,880 training contexts, 192 per prompt. Half the prediction positions are uniform over response positions 3–5, the other half over 6–50. At each context, draw 32 tokens from the original Qwen softmax and use the sample covariance of the logit gradients. This approximates the local curvature of conditional next-token KL under this context mixture. A ridge of 0.001 times the approximate largest eigenvalue stabilizes the solve. Conjugate gradients apply the Fisher without forming a dense matrix.
- The independent drift check uses 1,920 held-out contexts, 128 per prompt, with that same position weighting. Compute KL from the original to the edited distribution, in nats, and total variation over all 248,320 next-token probabilities. This is an average over fixed histories and does not bound the error on every event or the divergence of free-running responses.
- The CSV reports reductions as the protected Euclidean score minus each method's score. Approximate standard errors use paired differences within each of the 30 prompt and position strata, with 64 histories each and equal stratum weights. They describe sampling of histories at fixed prompts and edits. They omit variation from refitting or choosing different prompts.
- The additional off-path check removes contexts that could score a factor of a target at its intended position. For a single-prompt edit this only excludes positions within that prompt. It is a diagnostic of how much of the average drift falls outside the directly edited paths.
- The input-pair replay uses the panel from the 21M study with multiplicities intact. For each case, rank the possible next tokens after the shared prefix by their original marginal rate. Exclude both targets and the named control. Compare the same top 1,000 full n-gram rates under every edit, giving them equal weight. The relative L1 and normalized total variation columns cover **all** remaining endings. The latter removes changes in their total mass.

## Rare cases

The two prompt slices contain 2,797,645 retained responses. The tools and stress edits use the same prompt slice. All six target rates moved in the requested direction.

| Pair | Target changes under natural | Next-token KL, protected → natural | Other top 1,000 rates moving over 10%, protected → natural |
|---|---|---:|---:|
| [Tools](tools/result.json) | a guide +81.6%, a fascinating −21.9% | 7.16e−5 → 4.96e−6 | 40 → 14 |
| [Phones](phones/result.json) | a first +44.0%, a recent −41.2% | 1.05e−4 → 2.73e−6 | 19 → 5 |
| [Stress](stress/result.json) | a purple violin +50.8%, a purple submarine −26.6% | 2.22e−5 → 7.50e−7 | 517 → 301 |

The natural edit reduced mean KL on every one of the 15 prompts in each rare case. Its held-out log-rate contrast between the two targets was within 4.2% of the protected edit for all three cases. Natural updates required larger weight changes.

**Protection can fail to transfer.** The natural edits held “a list” and “a classic” within 0.001% of their original held-out rates. For the stress test, “a purple” rose 8.53% and “a purple galaxy” rose 6.03%, despite close agreement on the training law. In the tools case “a guided” rose 41.0% even as the average disruption fell.

## Common pair

The [full replay](common/result.json) uses 20,888,773 complete responses across 15 prompts. The protected Euclidean and natural edits achieved nearly identical target changes on these inputs.

| Event | Original rate | Protected Euclidean rate | Natural rate |
|---|---:|---:|---:|
| a structured | 1.2501% | 1.8654% | 1.8652% |
| a comprehensive | 4.6014% | 2.0718% | 2.0703% |
| a simple | 0.37670% | 0.37635% | 0.37653% |
| a | 20.5333% | 20.5336% | 20.5332% |
| All other endings after a | 14.3051% | 16.2201% | 16.2211% |

Mean next-token KL fell from 0.003102 to 0.002929 nats. The reduction of 0.000172 has a paired standard error of 0.000122, so the size and sign of the improvement are uncertain. KL was lower on 14 of the 15 prompts. Across the 1,526 contexts outside the edited paths it fell 31%. Mean total variation fell from 0.00812 to 0.00550 across all 1,920 histories, a drop of 0.00263 with a paired standard error of 0.00014.

The number of other top 1,000 completions moving by more than 10% fell from 255 to 234. **The largest changes got worse.** Mean absolute log change rose from 0.0813 to 0.0879, the 95th percentile rose from 0.278 to 0.383, and “a step” reached 3.57 times its original rate, compared with 2.12 times under the protected Euclidean edit.

Holding “a” and “a simple” fixed leaves a constraint on the total probability of the other endings. Suppressing “a comprehensive” released 2.531 percentage points and raising “a structured” used only 0.615 points. The remaining endings therefore had to absorb about 1.916 points, a 13.4% increase relative to their initial mass. This explains the need for redistribution while leaving open which endings should absorb it.

## Implication for future edits

Use the Fisher metric to control average drift. Where preserving particular rates matters, add their log-rate gradients as constraints and check them on held-out inputs. For mutually exclusive targets under a fixed prefix, balancing their **absolute** probability changes removes the forced redistribution to other endings. For longer events or classifier-defined events the same solve accepts any estimated log-rate gradient, but those estimators and generalization to new histories remain untested here.

## Reproduction

Each case has an independent replacement matrix in `edited.safetensors` and a `result.json` with subject hashes, training rates, solver residuals and per-prompt rates. Adapt the [original loading instructions](../../../experiments/qwen_rate_edit/README.md#files-and-use) by using the case's replacement file, the hash fields `original_sha256` and `edited_sha256`, and the literal key `model.language_model.layers.23.mlp.down_proj.weight`. Each `measures.npz` stores the marginal probabilities in the arm order in the JSON, and the per-context KL and total variation in that same order excluding the unedited arm.

The [local report](../../../experiments/qwen_rate_edit/natural_report.py) rebuilds both CSVs using the existing project tokenizer and evaluation data. The [tests](../../../experiments/qwen_rate_edit/test_natural.py) check the RMSNorm Jacobian, matrix-free Fisher product and inverse, the constrained solve, and the KL and total variation calculation. The [launcher](../../../experiments/qwen_rate_edit/launch_natural.py) runs a paid GPU job using isolated copies and refuses to overwrite the results directory.
