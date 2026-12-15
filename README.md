# Bidirectional rate estimation and editing

Train a model to predict missing tokens on either side of a language model execution. Use it to score a requested continuation, infer the inputs likely to produce it, or guide an edit to the language model. The same two transformer stacks answer every masked question.

[Training code](experiments/posteriorbench_gap/model.py) · [ARC consistency and error bounds](sequence_rates/notes/bidirectional_arc.md) · [Rate gradients](sequence_rates/notes/bidirectional_rate_gradients.md) · [N-gram editor](NGRAM.md) · [Classifier edits](experiments/pb_classifier_edit/README.md) · [Experimental findings](experiments/interpreter_study/INTERIM.md)

## Run locally

Use a checkout of this repository and Python 3.11 or 3.12. The demo trains on a two-bit subject, saves a checkpoint, and reports a forward probability and an inverse probability. It runs on CPU without a language model, data download or Modal account. Use a fresh output directory for each run.

```sh
python -m pip install -e .
rate-estimator demo --out runs/demo
rate-estimator score --run runs/demo/fit 1 0
```

The subject returns the parity of two independent fair bits followed by the first bit. Output `1 0` has probability 0.25 and identifies input `0 1` uniquely. The demo prints both exact values alongside the estimates. For a separate fit on the saved bank, run the same masked trainer used by the single-prompt experiments.

```sh
rate-estimator train --bank runs/demo/bank.pt --out runs/second \
  --steps 1024 --batch 16 --lr 0.003 --width 16 --normalize-exchange
```

## Training and scoring

1. Draw a matched input and continuation by occurrence. Keep the original positions. Draw the hidden count uniformly from 1 through the sequence length and hide a uniform subset of that size.
2. Update a left-to-right stack and a right-to-left stack with separate weights. Both can read the subject's activations only before the first hidden token. They exchange states after each local update. Later visible token identities remain available.
3. Average full-vocabulary cross-entropy across the hidden positions and the three training receivers. The receivers have direct discovery evidence, peer messages, or neither. Development loss selects the checkpoint.
4. Score with the isolated receiver. Hide the uncertain input and reveal requested output tokens one at a time. Add their conditional log probabilities. To reconstruct inputs, reveal the event and score input tokens in order.

The [random-order identity](sequence_rates/notes/random_order_masking.md) relates the expected masked loss to the mean log loss across reveal orders. Finite models can disagree across orders. Measure tail accuracy separately. The [capacity analysis](sequence_rates/notes/bidirectional_capacity.md) explains when inverse reconstruction requires information about the subject.

### Qwen mirror

The main [shared training procedure](experiments/posteriorbench_gap/mirror.py) uses Qwen3.5-0.8B and 15 PosteriorBench prompts. It predicts the continuation starting at response position three, integrating out the first two tokens. Training retains complete 50-token responses. The model learns a prompt offset for each training prompt. The other five prompts are reserved for separate experiments.

Each of the two width-1,024 stacks has 24 blocks and eight heads. Both read native layers in their respective directions, with normalization before cross-attention. Each of 38,208 training records gets 64 random masks per block of training, for 38,208 updates at batch size 64. The width-2,048 comparison checks the original splits and schedule. [Recorded settings and learning curves](results/mirror) · [Smaller runs and replay protocol](experiments/posteriorbench_gap/SAMPLED50.md)

Run cloud commands from the checkout root after configuring Modal. The asset command downloads the pinned model and first corpus shards for 20 prompts. Allow several GB of disk space. Set `RATE_DATA` to use a different local directory. The default is `data/`. Use `--archive PATH` for a local PosteriorBench v1.0.0 mirror.

```sh
python -m pip install -e '.[qwen,modal,analysis]'
rate-estimator assets
rate-estimator assets --verify-only
export RATE_VOLUME=rate-estimator-runs
modal volume create "$RATE_VOLUME"
rate-estimator mirror --width 1024
```

Create the volume only once. **The mirror command launches a paid GPU job.** By default it runs one training block. Use `--resume` after the previous worker stops to finish the active block or start the next one. The original open-ended run uses `--continuous` and continues to incur charges until stopped. The width-2,048 ablation needs the width-1,024 reference on the same volume. Large checkpoints remain on the volume. The local folder holds metrics.

To score a downloaded mirror, put `cursor.json` and its matching `a.pt` or `b.pt` from `prefix-prism/posteriorbench-gap/qwen-15-w1024-mirror/` in one directory. The scorer uses the best development snapshot inside the active slot. A single-prompt fit uses `best.pt`.

```sh
rate-estimator score --run runs/mirror --prompt wc_0346 264 31838
```

For a complete response, use `--full-response` with 50 IDs. The scorer adds the two input posterior log probabilities to the 48-token marginal log probability. A prefix probability refers to a specific start position. The [classifier workflow](experiments/pb_classifier_edit/README.md) handles behavior anywhere in a response and includes early stops.

## Editing a subject

For two n-grams sharing a prefix, start with the [deterministic output-row editor](NGRAM.md). Fit a portable patch, check it on different histories and apply it temporarily with `with edit.applied(model)`. The [example specification](examples/ngram.json) sets the targets and a protected ending. No trained mirror or prior edits are required. Try the complete CPU example after installation.

```sh
rate-estimator edit ngram demo --out runs/example.safetensors
rate-estimator edit ngram check runs/example.safetensors
```

In the [four Qwen comparisons](results/qwen-rate-edit-20261215/exact/README.md), both deterministic arms reduced the number of neighboring rates changing over 10% from 320 to zero across three rare pairs. The common pair still moved 191 of 1,000 neighbors under the output-only edit. All of these measurements use fixed histories.

### Other editing procedures

The isolated scorer has no live access to changed subject weights. For a sampled prefix, the inverse model proposes relevant inputs. A mixture with the training distribution preserves coverage. Evaluate the subject on the proposed inputs and differentiate its teacher-forced log likelihood with the importance weights held fixed. Self-normalization introduces finite-sample bias. Check the resulting edit by evaluating the changed subject independently.

| Procedure | Measurement | Report |
| --- | --- | --- |
| Posterior-guided last-MLP update | The pooled target ratio increased 3.31×. One prompt supplied 95.2% of the net increase in the first target. | [Common phrases](experiments/qwen_rate_edit/README.md) and [rare phrases](results/qwen-rate-edit-20261215/rare/README.md) |
| Constrained Fisher and deterministic edits | Compare target movement, drift and effects on 4,000 other completions. | [Natural gradient](results/qwen-rate-edit-20261215/natural/README.md) and [deterministic constraints](results/qwen-rate-edit-20261215/exact/README.md) |
| Full-response classifier intervention | A table-based forecast predicted a 2.04× lift in contrastive phrasing. Fresh paired generations measured 1.94× over four prompts. | [Seven classifier checks](results/pb-classifier-edit-20261215/README.md) |

See [the editing guide](EDITING.md) for commands, prerequisites, checkpoint selection, controls and the distinction between fixed-input and full-response edits. Model weights, patches, raw responses and replay caches stay outside Git.

## Other experiments

- [GELU cotraining](experiments/gelu_cotrain/README.md) tracks a changing subject and compares live activation gradients, ordinary sampling and posterior proposals.
- [Interpreter study](experiments/interpreter_study/INTERIM.md) compares predictions on unfamiliar small subjects and their edited versions. A small learned message-passing model gets the subject's connectivity explicitly. Its transfer results belong to that separate control. [Reproduction guide](experiments/interpreter_study/RUNBOOK.md)
- [ARC sequence benchmark](sequence_rates/README.md) retains the original law lengths, whole-trajectory holdout, three receiver roles and isolated prefix scoring. The verification record is evaluation-only.
- [Mathematical notes](sequence_rates/README.md#theory) cover posterior identities, coverage, estimator variance and mask design.

## Tests

```sh
python -m pip install -e '.[test,qwen]'
python -m unittest discover -s experiments -t .
python -m unittest discover -s tests -t .
python sequence_rates/notes/check_bidirectional_math.py
python -m sequence_rates.notes.check_bidirectional_arc
```

The tests use small local subjects. CUDA graph replay requires a GPU. Research launchers that depend on prepared ARC or Pile data list their external inputs in the corresponding guides.

For the previous reverse-training and phrase-rollout code, use [the last pre-migration commit](https://github.com/JeffreyOlmo/rate-estimator/tree/a7a1999a97f01da071f8f91312778c6b20fea0e2) with its original environment and checkpoint configuration.

For the retired width-64 and width-256 launchers and the GELU teacher-forcing pilot, use the [earlier experiment checkout](https://github.com/JeffreyOlmo/rate-estimator/tree/be7b6ac0779eecee72f085a48e3cad646a2f0239).
