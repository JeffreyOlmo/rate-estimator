# Checkpoint grids

Each row pairs a language model checkpoint with a masked query. The history model reads the training records that led to the checkpoints. A matched control sees the checkpoint times and visible tokens. The default excludes subject activations on the queries. The [greedy Qwen estimator](PILE_LARGE.md) uses read-only history for independent queries. The byte experiment below lets queries write to the grid.

## Train locally

Run `rate-estimator demo` to fit both CE models on built-in text. To use your own file, supply at least 33 bytes per subject step. This example takes the first 264 bytes. Choose a new output directory each time.

```sh
rate-estimator train --text README.md --out runs/custom --directional \
  --width 64 --depth 2 --steps 8 --rows 4 --updates 5 --probes 2
python -m experiments.checkpoint_grid.dashboard runs/custom
```

Open `http://127.0.0.1:38749/` while the dashboard runs. The server also writes a standalone HTML snapshot to the run folder. Choose `--objectives ce` or `--arms history` to run a subset. Training accepts `--device cpu`, `cuda` or `mps` for the estimator. The byte subject stays on CPU.

To repeat a trajectory, pass `--archive runs/custom/subject.pt` in place of `--text README.md` with the same subject step count and learning rate. The original research runs used `--source DIR` with a hash-verified Pile archive containing `corpus.json` and `corpus.pt`. That archive is external. A reproduction with custom text measures a different subject.

## Directional span variant

Pass `--directional` to the local trainer. Use a fresh output directory. The default remains the earlier
unrestricted grid. [Sampling, attention and query activations](directional.py)
are shared between training and evaluation.

* Select the total number of visible **distinct** draws uniformly from 0 to 4.
  Then select a pair of contiguous spans uniformly from those with that union
  size. The input span covers draws 1–4 and the output span draws 1–5. Either
  can be empty. The fixed start always appears separately. A draw is scored
  once and only if no copy is visible.
* Within each checkpoint row, input self-attention looks left and output
  self-attention looks right, including the current position. Both streams
  simultaneously read every opposite-stream position at every layer. The
  same projections serve both roles. Local, opposite-stream and history
  reads are separately normalized for softmax heads and summed. The two
  signed heads obey the same masks. History positions still read the full
  writable grid, mediating communication between different query rows.
  The directional constraints apply to direct self-attention edges only.
* The default directional model reads visible token IDs without a subject query pass. For the earlier activation control, pass `--query-activations` to the local trainer. The next two bullets describe that control.
* In the activation control, run the fixed start followed by the visible input span
  under every archived subject state, including initialization. An interior
  span is shifted next to the start, so its activations differ from those
  computed with the unobserved original prefix. No hidden token enters
  the trace. Map block outputs and final normalized states to the original
  input positions and leave hidden positions zero. Output tokens see these
  features via cross-attention. There are no query vocabulary logits in the
  model input. The control omits both query traces and training records.
* A learned time-axis attention read pools each visible input position's
  traces once before the estimator stack. The frozen traces are computed
  once per grid and shared by the three history models. At 129 checkpoints
  the float32 tensor has shape 129 × 5 × 129 × 192 (60.94 MiB). The main
  transformer still processes 5,386 tokens. Forward scoring reveals the
  same prefix in both streams and recomputes traces using only that prefix.

## What is visible

The [subject](subject.py) is a two-layer, four-head, width-64 causal transformer.
It starts at a uniform law and takes one plain SGD update per 33-byte window
(mean of 32 next-byte losses, default learning rate 0.05). We record the corpus hash
and screen whole native paths before collecting records. Step t means **after**
update t. Record t contains the training input and target at every position, the
block outputs and final normalized state both at initialization and immediately
before that update, both pre- and post-update raw logits, and the learning rate.
There are no explicit log-change or residual inputs. Step zero has no incoming record.

One optimizer step per estimator uses one shared grid drawn anew. It contains
initialization, the terminal checkpoint and one random checkpoint per interior
time stratum. Each row has an independent five-draw stochastic rollout from
a fixed space byte. The hidden count is uniform from one through five and the
hidden subset is uniform at that size. We mask the original draws before making
the input and output copies. No activation from a rollout enters the grid.

The [estimator](model.py) flattens each grid into one sequence. It learns on all
rows jointly, including evidence from checkpoints later than the queried step.
Each of six width-256 layers updates both the training records and the queries
with six softmax heads and two signed dot-product heads. The signed heads use
a fixed gain of 1/(16 sqrt(head dimension)) independent of sequence length.
The step control has the same parameters, token count, time/position codes and
visible query tokens across the grid. Its history slots contain no training
text, activations, learning rate or logits. This measures the extra information
in the training records given the visible queries. Independent grids never attend
to each other.

## Three mutually exclusive objectives

All variants start with identical parameters and a zero output projection.
Average the two tagged logits for each duplicate draw. Give distinct masked draws
equal weight within a path and each checkpoint row equal weight in a grid.

| Mode | Target at a hidden position | Loss |
| --- | --- | --- |
| ce | Sampled token | Cross-entropy |
| cumulative | log p(t) minus log p(0) | Mean squared error across 256 entries |
| local | log p(t) minus log p(t−1) | Mean squared error across 256 entries |

For both change losses, p is the subject's full next-byte softmax **on the
independent query's actual causal prefix**. Score the identical prefix under
both states. Local uses the preceding native update even if the grid skips it.
Both change targets are zero at initialization. These labels stay outside the model.

The two regression tasks ask the model to predict causal changes from partial
evidence. With hidden predecessors or visible successors, their population targets
can differ from changes in the masked conditional distribution. CE directly
supervises that masked conditional. Compare arms by common event metrics, since
the three loss values have different units.

## Reading results

[Scoring](evaluate.py) alternates final-LM and uniform prefix proposals, excluding
every four-draw prefix sampled in estimator training. Each prefix contributes
all 256 endings. The default eight distinct prefixes give 2,048 five-byte events.
This is a probe set, with no claim of representing the full rare tail.

We reveal bytes left to right, keeping the other rows as matched, independently
sampled distractors. CE uses terminal logits. Cumulative adds the predicted
displacement to the uniform initial law. Local adds signed predictions over
**every** native update before normalization, using a stratified grid containing
each required update. No true intermediate query logits are supplied as anchors.
This makes local evaluation more expensive and permits errors to accumulate.
The scoring path uses fully visible preceding bytes and no visible successors.

- `metrics.json` gives median multiplicative factors, mean absolute natural-log
  errors, shares within a factor of two, true-rate decades and calibration by
  predicted decade. A separate held-out grid gives the objective-specific loss.
- Always-rare events have exact peak probability below `--rare-cutoff` (default
  1e-11) across **all** states, including initialization. Became-rare events end
  below the cutoff after reaching it or higher. Empty groups report n = 0.
- `*.events.pt` saves prefixes and log probabilities at the true peak, true
  endpoint and predicted endpoint. `loss.jsonl` records all training losses and
  step selections. `config.json` records seeds, settings and data provenance.
- `subject.pt` stores the complete native trajectory and records. Each estimator
  checkpoint can be loaded with `experiments.checkpoint_grid.train.restore`,
  which returns the model, objective name and control flag.
