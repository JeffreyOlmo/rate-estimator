# Posterior-guided Qwen rate edit

For a new n-gram intervention, use the [standalone output-row editor](../../NGRAM.md). The protocol below reproduces the earlier posterior-guided comparison.

The experiment uses the [inverse proposal method](../../sequence_rates/notes/bidirectional_rate_gradients.md) on the 15-prompt mirror. The subject is Qwen3.5-0.8B, revision `2fc06364715b967f1860aea9cf38778875588b17`. The intervention increases the log rate of ` a structured` and decreases the log rate of ` a comprehensive` at response positions 3–4. Both include the leading space and share token 264. The controls are ` a simple` and the single token ` a`. All four are scored over the same prompts and input pairs.

## December 15 result

One update using the mirror at step 20,480 increased the ratio of the two target rates by **3.31×**. The table pools the 20,888,773 complete rows from the 21M panel, with 258,539 distinct prompt and input-pair combinations. The original archive supplies the recorded column. The other two columns use teacher-forced subject probabilities on the same inputs. [All 15 prompts and pooled rates](../../results/qwen-rate-edit-20261215/rates.csv)

| Event | Recorded | Before | After | Relative change |
|---|---:|---:|---:|---:|
| ` a structured` | 1.2215% | 1.2501% | 1.8653% | +49.2% |
| ` a comprehensive` | 4.6504% | 4.6014% | 2.0717% | −55.0% |
| ` a simple` | 0.3514% | 0.3767% | 0.3943% | +4.7% |
| ` a` | 20.5471% | 20.5333% | 20.5194% | −0.07% |

The suppression held on all 15 prompts. The increase held on four. Prompt `wc_1405` contributed 95.2% of the net increase, moving from 12.74% to 21.49%. Removing both `wc_1405` and `wc_1611` leaves a slight decrease in the first target on the other 13 prompts combined.

The edit was 0.07045% of the original matrix's Frobenius norm. The two sampled gradients had cosine similarities 0.999976 and 0.999971 to full training enumeration. The proposed changes of +0.6 and −0.6 nats became +0.400 and −0.798 on replay. The maximum absolute log-probability error against the end-to-end check was below 0.000027 nats. This is one edit on common phrases with concentrated input mass. Generalization to rare events and repeated optimization remain open.

## How the edit works

The training law weights the 15 prompts equally and uses the empirical frequency of the first two response tokens within each prompt's training split. No rows of the 21M panel enter the gradient or step size. The targets were selected from frequent training bigrams. This is an exploratory intervention on common events.

For each bigram, query the frozen mirror for its output probability by prompt. Normalize those values over prompts. Within each prompt, score the two input tokens in order with the output bigram visible. Normalize the inverse scores over the distinct training pairs for that prompt. Mix the resulting joint proposal with 15% of the training law to preserve coverage. Use 1,024 draws with replacement per target and self-normalized importance weights proportional to the input law times Qwen's teacher-forced probability divided by the proposal. Differentiate only the subject likelihood. Repeated draws are grouped exactly.

Let $G$ have the two estimated log-rate gradients as rows in the coordinates of the final MLP down projection. Solve for the minimum-norm edit $G^T(GG^T)^{-1}(0.6,-0.6)^T$, capped at 2% of the original matrix norm. Freeze this single step before computing the fully enumerated training gradient diagnostic or scoring the held-out panel. The last MLP projection acts independently at each position after the last attention operation. Its inputs can therefore be shared between the two models. The worker checks the shortcut against an end-to-end forward pass on eight contexts for both weights.

## What the rates measure

The [dashboard reference](../../artifacts/posteriorbench-gap-wc0055-v1/.calibration/posteriorbench-21m/settings.json) selects rows 1,000,000 through 2,399,999 inclusive per prompt from PosteriorBench v1.0.0. Check the exclusion pair on the full prompt and response, including the boundary, and retain complete 50-token responses. The panel builder checks all 12,938 published n-gram counts before saving any prompt's summary.

The main comparison uses each retained row's recorded first two response tokens as fixed input. For each prompt and pair, sum the two teacher-forced log probabilities, exponentiate, and average with the original multiplicities. For the single-token control use only the first factor. Pool prompts by retained row count. The paired standard error measures variation from sampling input pairs within prompt, holding prompt counts and the edit fixed.

The recorded frequency uses the original sampled responses. The before and after columns integrate the two Qwen distributions over the same empirical input law. These are expected rates. They do not condition freshly generated outputs on subsequently reaching token 50. Differences between the archive and the replay can reflect that selection, generation runtime and numerical precision. The experiment does not measure full-response quality.

An additional check in `result.json` weights each input pair by the model's own probability of its first two tokens before and after the edit. The `model_weighted` field sums those joint probabilities on observed input pairs only. The `mass` field gives their total input probability. Do not treat this partial sum as an exact unrestricted rate.

## Files and use

A full run produces the following files.

- `panel/<prompt>.npz` stores distinct input pairs, multiplicities and observed event counts.
- `result/logp.npz` stores one array per prompt in panel order. Axes are pair, before/after, and four event log probabilities followed by the model log probability of the input pair.
- `result/result.json` stores the checkpoint selection, training diagnostics, tensor hashes and full-precision summaries.
- `result/qwen-last-mlp.safetensors` contains one **replacement matrix** for `model.language_model.layers.23.mlp.down_proj.weight`. Never add it to the old weights.

Use a fresh copy of the pinned text model. The replay runs the tower in BF16 and the last down projection, final residual addition, normalization and vocabulary projection in FP32 on both sides. To reproduce the edited logits with a Hugging Face Qwen3_5TextModel named `lm`, use the following in evaluation mode with gradients disabled.

```python
from safetensors.torch import load_file
import hashlib
import json
import torch

info = json.loads((result_dir / "result.json").read_text())
layer = lm.layers[-1].mlp.down_proj
old = layer.weight.detach().float().contiguous().cpu().numpy()
assert hashlib.sha256(old.tobytes()).hexdigest() == info["original_fp32_sha256"]
replacement = load_file(result_dir / "qwen-last-mlp.safetensors")[info["key"]]
assert hashlib.sha256(replacement.numpy().tobytes()).hexdigest() == info["edited_fp32_sha256"]
layer.weight = torch.nn.Parameter(replacement.to(layer.weight.device), requires_grad=False)
layer.register_forward_pre_hook(lambda module, args: (args[0].float(),))
hidden = lm(input_ids, use_cache=False).last_hidden_state
logits = hidden[:, -1].float() @ lm.embed_tokens.weight.float().T
```

From the project root, use `python -B -m experiments.qwen_rate_edit.report` to recheck saved probabilities and rebuild the CSV locally. The panel and launch modules use paid Modal jobs. The launcher refuses to overwrite the result directory and reads the best saved snapshot from the live run's rolling checkpoint. A later run may select a different snapshot. The saved edited matrix is sufficient to replay this intervention without the estimator.

## Follow-up studies

The [editing guide](../../EDITING.md) gives all commands in order. The [rare-pair](../../results/qwen-rate-edit-20261215/rare/README.md), [natural gradient](../../results/qwen-rate-edit-20261215/natural/README.md) and [deterministic](../../results/qwen-rate-edit-20261215/exact/README.md) reports describe their own constraints and evaluation populations. The public snapshot contains tables and manifests. Reproduction generates the tensor files locally.
