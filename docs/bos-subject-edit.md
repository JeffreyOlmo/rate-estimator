# Edit a subject through a frozen future-rate estimator

Apply the subject-edit commit to the checkout containing the all-future
trainer (`benchmarks/arc_gelu_all_laws.py`). The edit branch is an overlay
for that checkout.

Use an ARC GELU subject and a matching subject-only v2 checkpoint trained with
`supervision="all_future_tokens"`. Give the subject its training-time start
token alone. Prism encodes this single history, reads the requested future
offsets and returns a normalized vocabulary distribution at each. Adam
differentiates through those heads and the subject's BOS activations into its
final MLP output matrix. The estimator, token embeddings and unembedding stay
frozen. Each update uses the same BOS input; it draws no tokens and trains no
estimator.

From the checkout containing the all-future trainer, for example:

```sh
python -m rate_estimator.subject_edit runs/my-estimator/latest.pt \
  --reference /path/to/gelu-reference --output runs/point-edit \
  --bos-id 1 --query 1110 --offsets 8
```

Use the token IDs and offset from **your training data**. Here `1110` is GELU’s
` point` token. Select a single offset, a comma-separated list, or `all`.
Offset `d` reads the winner label in training column `d` from the first visible
column (zero). In the linked ARC trainer, `aligned_rollout` puts the first
generated output in column `L` for a prompt of length `L` including its start
token. Use offset `L` for that endpoint. With multiple offsets the target is the
mean of the selected position-specific rates. A probability of *ever* seeing a
token in a window requires its own event labels.

BOS gives an unconditional prediction only for a population whose windows start
with that token. The head learns its future distribution from supervision. Two
laws with identical BOS activations and offset yield the same single-history
prediction; choosing a law-specific checkpoint or supplying a trained law
indicator is necessary to distinguish them.

On the research volume, run the same code with:

```sh
modal run benchmarks/edit_subject_modal.py::edit \
  --checkpoint /results/rate-estimator/my-estimator/latest.pt \
  --reference /results/arc-lpe-gelu1-20261121-01 \
  --output /results/rate-estimator/point-edit \
  --bos-id 1 --query 1110 --offsets 8
```

## Objective and verification

For selected offsets `d`, write `p[d]` for Prism's estimated distribution and
`p0[d]` for its detached value before editing. Let `D[d]` be total variation
between these distributions conditional on the winner being a token other than
`q`. The loss is

```text
log(mean_d p[d,q]) - log(mean_d p0[d,q]) + 0.5 * mean_d (D[d] / drift_scale)^2
```

The default drift scale is 0.006. It is a penalty scale, so measured drift may
exceed it. Conditional normalization lets the remaining tokens absorb the mass
freed by reducing the query rate. Preservation is measured separately at each
offset. The reference and rates in the optimization objective are estimator
predictions. Calibration at the original subject weights does not establish
calibration or gradient accuracy after an edit.

The new output directory contains a loadable native `subject.pt` and `edit.json`
with settings and estimated rates at step zero and after every update. To check
actual winners, pass `--panel heldout.pt`, a weights-only PyTorch dictionary
mapping **each selected integer offset** to a rank-two integer tensor of
complete native input contexts. Supply independent, equally weighted,
unpadded rows from the intended law, beginning with the same start token.
Each row ends immediately before the native decision being scored. The audit
compares the starting and edited subjects on identical fixed contexts and
reports target wins, newly introduced and removed wins, and other-token
distribution drift. If editing changes an upstream rollout law, this fixed-input
audit measures the effect conditional on the original contexts. A fresh
end-to-end evaluation under the changed law is a separate measurement.
