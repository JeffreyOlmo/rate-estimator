# PosteriorBench bidirectional estimator audit

December 14, 2026 · Local dashboard on port 8793 · `artifacts/posteriorbench-gap-wc0055-v1`

**The current shared-prompt model reads Qwen activations in both stacks.** The [original pilot](README.md) used forward-only native attention. Its historical results below use the architecture stored in each checkpoint. Both layouts implement the directional streams, simultaneous exchanges, masked loss and law-only scorer in the [original proposal](../../sequence_rates/notes/bidirectional_gap_training.md).

## Shared-prompt follow-up

I replayed the first update of `qwen-15-w64-8192` locally on CPU. The [update check](audit_update.py) regenerates Qwen states from the original prompt and responses, skips the training cache, and replaces every forbidden state with NaN. It uses the saved settings and the original sampler seeds. For the first prompt, `wc_1405`, the loss matched the published 12.288248 exactly. The gradient norm differed by 0.00000143. All 24 native-attention layers in each direction received gradients. Only the selected prompt offset received a nonzero gradient. After AdamW, 225 dev log scores across the 15 prompts agreed within 0.00000455 nats. The sample takes five three-token paths per prompt and includes their shorter prefixes, some of which repeat.

I also recomputed the screened splits and all 4,453 dev and 12,938 test events from the pinned source. The [panel audit](audit.py) checks the prompt-specific denominators, training hits, held-out hits, conditional score ordering, equally weighted dev loss and checkpoint selection. Later shared weights were unavailable locally, so only the first update has an independent prediction replay. Neither check establishes that the model learns useful conditioning.

### Evidence use on matched dev targets

For each token position I subtracted the parent log rate from the event log rate. I held the target token and position fixed and varied either the prompt at fixed output prefix or the output prefix at fixed prompt. Both comparisons use **the same dev draws**, restricted to events with at least one alternative of each kind. Each alternative context is weighted equally, and actual events are weighted by their dev counts. Positive gain means the real context assigned higher log probability to the target.

| Step 1,536 | Matched draws | Prompt gain | Prefix gain | Mean absolute change under a prefix swap |
|---|---:|---:|---:|---:|
| Second output | 637 | 0.25533 | 0.02999 | 0.08109 |
| Third output | 280 | 0.09689 | −0.00957 | 0.07321 |

All figures are nats per matched token. The model responds to preceding tokens, but their predictive benefit is uneven. The panel contains only observed events, so matches favor common tokens. These values do not estimate the effect of arbitrary swaps on the full dev distribution or isolate the effect of Qwen activations. Law-only scoring has no native states.

Through step 1,536 the deterministic sampler generated 36,864 masks. Exactly 741 matched scoring with no visible outputs, eight matched one visible output and zero matched two or more. The planned 8,192-step stream includes 3,918, 59 and six exact matches for prefix lengths zero, one and two respectively, and none for longer prefixes. Each mask also trains the other hidden targets. Useful predictions can transfer from related masks, and sparse exact coverage alone does not identify the cause of weak conditioning.

### Implementation checks

- The shared scorer now requires an explicit prompt ID. The monitor checks bank order and restores the original prompt and training mode, including on error. The existing loop already selected a fresh prompt and training mode on every iteration.
- The sampled-bank loader now rejects reused occurrence keys across splits, inconsistent prefix keys, and first-token states that depend on the second token. Packed replay rejects out-of-range positions, held-out rows and aliases with incompatible prefixes. The four local banks and both packed replay files passed. I reproduced these failures on deliberately altered copies.
- New single-prompt checkpoints and replay indices include a digest of the ordered tokens, splits, prefix keys and input tape. Legacy artifacts retain metadata checks. An inherited best checkpoint may have a shorter training horizon. Its model and optimization settings still have to match.
- Both archived 2,048-step width runs took 1,898 AdamW updates on native projections. All 150 skipped batches had zero visible native keys. The two archived test path files reproduced every reported continuation depth within 7 × 10⁻¹⁵ nats per token.

Run the shared checks from the repository root with the pinned source available.

~~~sh
source_root="${RATE_DATA:-data}"
export PYTHONPATH="$source_root/runtime"
base=artifacts/posteriorbench-gap-wc0055-v1
run="$base/qwen-15-w64-8192"
python -B -m experiments.posteriorbench_gap.audit "$base" --source "$source_root"
python -B -m experiments.posteriorbench_gap.audit_update "$run" --source "$source_root"
python -B -m experiments.posteriorbench_gap.conditioning "$run" --matched-dev
~~~

## Historical pilot architecture and evidence

| Question | Implementation and check |
|---|---|
| What is the subject? | A fixed Qwen3.5-0.8B prompt for `wc_0055`. A learned forward vector represents one law per fit. These runs cannot test generalization across the eight ARC prompt laws. |
| Are the streams independent? | Each has its own embeddings, missing-token representations and 24 blocks with four heads. The shared readout combines both final states. All six local checkpoints had width 64. |
| Does the backward stream actually read right to left? | Yes. Its local self-attention permits positions on and above the diagonal. Forward self-attention uses the lower triangle. Both exchanges consume the two local states before either exchange, including in the first and last block. These exchanges are unrestricted across positions within the same example. |
| Which activations can enter? | The pilot reads each matching post-block residual in forward order. It zeros states from the first gap onward before projection and excludes those keys from attention. A visible suffix can supply token identities. Its contextual states remain hidden. No subject weight matrices enter the estimator. |
| How do the three receivers communicate? | The first receives two independent discovery inputs. The second receives a causal message from the first before the stacks. The third is isolated from both. All three share one mask and the same permitted native prefix. Swapping discovery histories leaves the isolated output unchanged. |
| What is optimized? | Sample training occurrences with replacement, average categorical CE over all hidden positions per receiver, then average over receivers and draws. The two-level group and token probabilities normalize across the 248,320-token vocabulary. Only development output loss selects the checkpoint. |
| What is scored? | The isolated receiver hides X and the entire unrevealed output tail, without discovery inputs or native states. It reveals each query token before predicting the next and sums log probabilities. The optional inverse audit uses a defensive proposal and ordinary importance sampling. The combined estimator in [section 6](../../sequence_rates/notes/bidirectional_math.md) is a separate inference proposal. |

### Reverse depth

In [the model](model.py), the backward blocks are indexed by exchange step. In the pilot there is no backward connection to a particular subject layer. Renaming backward block $t$ to $L+1-t$ has no observable effect, and reversing the execution of trained blocks would change the checkpoint's function.

**After the audit, mirrored native attention became the default for [new fits](train.py).** Forward step $t$ reads native layer $t$ and backward step $t$ reads layer $L+1-t$ at full depth. With subsampled layers, the backward stream traverses the selected layers in reverse. The backward stream uses anticausal native attention intersected with the same fully visible prefix. A hidden backward query therefore receives no direct native keys. Visible backward states can send information through the exchanges. Both streams receive no native information on scoring masks.

The historical checkpoints in this report retain forward-only native access. Use `--no-mirror-native` to reproduce that architecture in a fresh fit. Resumes inherit the checkpoint layout and reject incompatible overrides. None of the rates in this report tests the extra projections. A comparison would need to account for the extra parameters and compute.

## Why the masking distinction affects interpretation

The original `mixed` assignment draws general gap pairs with probability 1/2, forward masks with 1/4 and posterior masks with 1/4. The `scoring` control always draws a forward mask. Both use equal weight per hidden token. General and posterior draws can also produce forward masks.

Let $G_{0j}$ hide all $n$ inputs and reveal the first $j$ outputs. The expected share of each receiver's CE assigned to its next output under exactly the scoring evidence is

$$
S_F=\sum_{j=0}^{m-1}\frac{\Pr(G_{0j})}{n+m-j}.
$$

For `mixed`, the numerator is $1/(2N)+1/(4m)+\mathbf 1_{j>0}/(4nm)$ with $N$ legal gap pairs. For `scoring` it is $1/m$. The denominator comes from the masked-token average.

| Task | Legal masks | Mixed | Scoring masks only |
|---|---:|---:|---:|
| 2 inputs and 3 greedy outputs | 27 | 10.41% | 26.11% |
| 2 inputs and 48 sampled outputs | 4,707 | 2.37% | 6.25% |

These numbers measure objective coefficients. Gradient magnitudes also depend on prediction errors and parameter sensitivity. For the isolated receiver's contribution to the total three-role loss, divide by three. The 48-output mixed run therefore assigns about **0.79 percent** of its full objective directly to the isolated next-output queries. Other tasks can still transfer. The later note assigns 50 percent to forward prediction before accounting for overlaps. That would require a different training loss.

The long greedy runs replayed at 10.53 and 26.10 percent respectively. In the mixed run 36.04 percent of rows permitted at least one native position. Scoring masks permit zero. Thus the comparison changes both the questions and the availability of native features. The clean activation ablation is `mixed` versus `mixed --no-native` with matched draws.

## Checks on the dashboard data

I verified the pinned input digests, split IDs and tokens against the original recorded responses. The screening code checks the entire native trajectory, including the prompt boundary, before truncation. Greedy replay also checks the generated trajectory before retaining traces. The [greedy pilot](prepare.py) retained 4,096 draws. The [sampled experiment](SAMPLED50.md) conditions on a full 50-token response and retained 4,018. The dashboard's concentration graph describes the original pilot. The 48-output dev panel samples two positions per row and weights positions equally. The displayed rate panels cover only output prefix lengths 1–3.

| Run | Local checkpoint step | Recomputed dev nats per output token | Panel check |
|---|---:|---:|---|
| `mixed` | 256 | 1.898111 | Exact |
| `scoring` | 256 | 1.571263 | Exact |
| `mixed-2048` | 896 | 1.238709 | Exact |
| `scoring-2048` | 1856 | 1.032004 | Exact |
| `sampled50/mixed-2048` | 128 | 7.929488 | Published step 1 matched its original checkpoint. Step 128 checked separately in memory. |
| `sampled50/scoring-2048` | 384 | 7.412758 | Exact |

These are snapshots during the audit. The four greedy panels contained 72 dev and 156 test events each. Each sampled panel contained 171 dev and 455 test events. I recomputed held-out counts, training counts and prefix scores. For mixed step 128 the published rates still ended at step 1. I regenerated the step 128 panels in memory and compared them with the public scorer. They matched exactly. The dashboard now distinguishes the latest logged step from the latest published rates.

A seventh run, `sampled50/mixed-w256-2048`, was streaming results without a local checkpoint. Its settings and [launcher](https://github.com/JeffreyOlmo/rate-estimator/blob/be7b6ac0779eecee72f085a48e3cad646a2f0239/experiments/posteriorbench_gap/modal_width.py) select width 256 and the same two stacks. The reconstructed parameter count was 55,229,669. The first batch loss agreed with the logged GPU loss to within $10^{-6}$ nats on CPU. This does not verify the learned weights.

### Numerical consistency of native prefixes

For a deterministic subject the permitted states should be a function of the visible prefix alone. The greedy tape passed this check. The sampled cache used different replay lengths for different training rows. Among repeated training prefixes actually exposed by the planned masks, 751 of 2,937 cross-length comparisons differed, with a maximum absolute difference of 0.0009765625. All 1,400 same-length comparisons matched. This pattern is consistent with rounding from different computation shapes. It gives no evidence that the estimator read a hidden future token.

New [sampled cache builds](sampled.py) store one common value per exact prefix across lengths. I tested this change on copies of the original cache, layer by layer. Including padding, the number of unequal repeated prefixes fell from 1,246 to zero across 4,831 comparisons. Existing banks, checkpoints and metrics were left intact. Reusing an old bank retains its original values.

## Recheck

Run from the repository root with the local replay runtime available.

~~~sh
python -B -m experiments.posteriorbench_gap.audit artifacts/posteriorbench-gap-wc0055-v1/sampled50-permutation/permutation-w64-2048
python -B -m unittest discover -s experiments/posteriorbench_gap -t .
~~~

The [checkpoint audit](audit.py) checks the saved configuration, selected step, dev loss, sampler state where saved, and published panels. It substitutes invalid hidden IDs and nonfinite forbidden activations in all 27 greedy masks and 51 probes over the longer sequence. The [architecture tests](test_architecture.py) also assemble the two directions independently, verify their simultaneous exchanges, test both native layouts and check the law-only chain. These checks cover the saved estimators and data. They do not retrain the runs or regenerate the full subject tape.
