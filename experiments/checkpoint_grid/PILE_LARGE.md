# Five greedy Qwen tokens under hidden Pile prompts

[Score with the released weights](../../README.md#score-a-qwen-continuation) · [Input manifest](../../results/pile-inputs.json) · [Selected snapshots and metrics](../../results/continued.json) · [Likelihood and sampling intervals](../../research/paired_likelihood_bounds/README.md)

The estimator sees checkpoint time and previously revealed output tokens. Every training record pools 32 positions into four attention slots. Each query reads the pooled history without changing it. Both shifted views hide the target and suffix. [Model and forward scoring](greedy_fit.py) · [Training and evaluation](large_fit.py)

The public inference files contain fitted parameters and the fixed attention keys and values computed from training records. Qwen supplies static token embeddings. No subject forward pass runs during scoring. The archive layout below documents the original training inputs. Raw prompts, trajectory shards and the subject checkpoints are external to this release.

## Sampling

The source is the Qwen-tokenized Pile index on the same volume. The input sampler starts from the training document IDs, removes the 51,200 prior study documents including all Qwen update windows, and assigns the remaining documents to training, validation and evaluation by a seeded permutation. Each split samples eight-token windows without replacement using document ID and starting offset. Adjacent windows can overlap within a split. Equal strings at distinct corpus positions retain their frequency. Document separation does not guarantee independence of windows from the same document.

The sampler checks every full source document for the excluded adjacent pair. It skips windows containing a stop token. The generator checks every complete prompt and continuation for that pair, including the join. It skips a paired observation if either arm fails and takes replacement positions from the same split's randomized reserve. Each row keeps its provenance.

## Files

Load each tensor with `torch.load(path, map_location="cpu", weights_only=True)`.

| Volume file | Contents |
|---|---|
| train_00.pt through train_15.pt | Shape [257, 1024, 20]. Rows 0 through 255 are training. Row 256 is validation. |
| eval_00.pt through eval_19.pt | Shape [500000, 15]. All were decoded on final Qwen at step 256. |
| *_inputs.pt | Candidate windows and reserves, including source IDs and offsets. |
| subject_history.pt | Training-example features and IDs. No query activations. |
| subject_config.json | Qwen provenance and inverse-temperature schedule. The earlier small study's prompt counts in this file apply only to that study. |
| *_status.json | Worker time, excluded count and SHA-256 on completion. |

Columns 0–7 are the eight context tokens. Column 8 is the Pile document ID and column 9 the zero-based token offset. Columns 10–14 contain the greedy output. Training shards also include columns 15–19 with the annealed output. The two arms have identical outputs from step 192 onward. Prompts and provenance remain outside the estimator. To recreate the matched panel, concatenate training shards on axis 1 and evaluation shards on axis 0.

The shared subject is pretrained Qwen3.5-0.8B, Pile fine-tuned with 256 AdamW steps and the pretrained output matrix frozen. Inverse generation temperature is t/(192−t) up to step 191. Step 0 uses uniform sampling. Step 192 onward uses exact argmax. For the greedy arm every step uses argmax. Cached decoding uses full precision and a fixed five steps, without early termination. Each training worker replays the original subject updates, checks the training loss at each step, and compares every final model tensor to the saved subject. Replay lets all workers compute their own share of the inputs without permanently storing 257 copies of the 0.8B model.

## Estimators and evaluation

**Reference-rate cutoff for the 10 million prompts.** Use empirical rates ≥ 10⁻⁴ for comparisons of individual five-token probabilities. Pool all shards first, retain counts ≥ 1,000 and divide by the original 10 million. The corresponding entry in the large fit is `final.by_count["1000"]` for each arm. Smaller counts can contribute to aggregate held-out log loss, but their individual frequencies are too noisy for rate calibration.

The paired history-only estimators use matched initial weights and permutations. Each update takes two occurrences per training checkpoint. One epoch is 8,192 updates. Each arm fits at least one full epoch and checks validation every 256 updates. The plateau criterion is ten checks without a 0.002 nat/token improvement, with a two-epoch limit. Validation uses all 16,384 held-out contexts at step 256. The lowest validation loss selects a snapshot per arm. There are no hidden-context or query-activation inputs. The visible sequence prefix and subject-training history supply the evidence.

The validation split selected the checkpoints. The continuation decision followed an earlier evaluation on the same test panel. The final `event_rates.pt` file stores distinct five-token sequences, observed counts, natural-log estimates for the two arms, their names, and the denominator. The empirical frequency of a sequence is its count divided by 10 million. The smallest positive frequency is 10⁻⁷. A zero count does not establish a zero population probability. Evaluation cross entropy weights each distinct sequence by its observed frequency. Total variation includes estimates outside the observed support. Calibration dots show a fixed uniform sample of at most 30,000 distinct output sequences. Decade means and summary scores use all distinct outcomes. The empirical law is finite and rare counts are noisy estimates of a broader Pile distribution.

### Continuation to a validation plateau

The first fit hit the two-pass cap with both validation curves improving. Its files and results are unchanged. The [continued fit](../../results/continued.json) starts from both 16,384-update snapshots. It reinitializes AdamW because the archived checkpoints contained weights only, advances the sampling generator past the same two permutations, and tapers the peak learning rate from 0.000015 to 0.000001 over 4,096 additional updates. The same ten-check plateau rule and validation set apply. Greedy-only stopped at 22,016 updates and selected update 21,504. Annealed stopped at 21,504 and selected 21,248. Both were evaluated on the same test set already used for the two-pass report.
