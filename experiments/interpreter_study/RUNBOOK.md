# Reproduction guide

Run from the repository root. This experiment is isolated in `experiments/interpreter_study/` with local artifacts in `artifacts/interpreter_study/`. Archived ARC and PosteriorBench runs are never overwritten. The original width-64 ARC trainer lives in the separate research workspace. This study uses a separate runner for the bidirectional variants and their controls.

## Execute and inspect

The following local checks use PyTorch and NumPy. All accelerators in the study run on the existing project volume, with separate output names. Launches incur compute charges. Use the recorded JSON requests as the authoritative configuration.

```sh
python -B -m unittest discover -s experiments/interpreter_study -t . -v
python -m json.tool experiments/interpreter_study/matrix.json
modal run --detach -m experiments.interpreter_study.remote::main --stage gelu \
  --name reproduce-balanced --config '{"data":"stoch-a","mode":"balanced","steps":32768,"patience":6144}'
```

Each accelerator job creates its own directory under `/results/prefix-prism/interpreter-study-dec15-v1/` on `rate-estimator-runs`. Fresh names are required, including child names in multi-model batches. The job stores the exact study source and parent estimator, training and evaluation manifests, and checkpoints with the model configuration. The local request, call ID and returned summary are saved under the job name. In batched jobs, the training checkpoints occupy per-arm sibling directories in the volume. Check for `complete.json` there or `summary.json` locally. A failed attempt retains a partial directory. Use a new name after any failure.

## Data lineage

1. `prepare` produced stoch-a. `reference` verified the original native greedy archive for greedy-a. `panel` enumerated exact-a on stoch-a. `other` generated off-a from the **same prompt draws** and independent forced suffixes. The complete trajectories passed the adjacent-pair exclusion. All input lengths are the original lengths. The stochastic experiment fixes decoding temperature to one for eight positions including any EOS. The native experiment uses the full 32-step greedy trajectory.
2. The first GPU parity attempt (parity-a) found CPU-based indexing in graph capture. Replacing depth-list indexing by stacking device slices fixed capture. parity-b compared losses and gradients with ordinary backpropagation. The 12 comparisons include a repeated graph call after an optimizer update. Later changes add a flattened teacher readout, paired random draws across mask controls and optional measurement checkpoints. Data generation checks agreement with sequential native calls. Exact configuration and sources for each run are preserved remotely.
3. `gelu` trains only on the named training, discovery and dev banks. The dev panel uses 1,024 fixed factors per law with equal counts by position. Selection is isolated mean loss. In dedicated known-input or first-position controls the dev query matches the trained query. Training loss weights actual trajectory occurrences, including repeats. The isolated next-token scoring arm sees only the law and revealed prefix. Other masks also train reconstruction of inputs and later outputs. At a scoring mask all prompt positions are hidden so the native tape is empty. Access differences can help indirectly through shared parameters.
4. `score` resolves and locks best checkpoints or specified intermediate snapshots before loading the test panels. Files named `metrics-*.npz` contain the raw arrays used for analysis. Test labels do not enter training. See EVALUATION.md for the estimands.
5. `teachers` trains the controlled subjects and online estimator together, then replays the subject alone. `meta` uses a restricted training history. `meta_eval` evaluates frozen models on the retained subjects and edits. Details are in LAB.md.

## Experiment groups and analysis

[matrix.json](matrix.json) records the planned batches after the initial development fits, before opening their new test scores. The completed request and training summaries in [the artifact directory](../../results/interpreter_study) identify the actual budget and whether a fit stopped early. An arm may be part of a batch with a different name. For a fresh run change both the batch name and all affected child names. Resume, baseline and evaluation references must point to the corresponding training names. Checkpoints include model configuration. At resume, the trainer restores both random streams and the pending law order, checks that the original development loss is reproduced, and verifies the new captured gradient on the first incoming minibatch.

The main runner supports `more` for the larger teacher cohort, `expand` for independent stochastic top-up rows, `edits` for the supplemental GELU intervention, `timing` for hardware measurements, and `finite` and `finite_eval` for the controlled mappings. Qwen requires the separately pinned image in `experiments.interpreter_study.qremote::main`. Its stages are `qcheck`, `qprepare`, `qtrain` and `qscore`. It needs the archived checkpoint and twenty prompt banks at the location defined in qremote.py. Qwen data preparation is the only stage that replays this subject on the unrelated corpus.

The following local steps regenerate tables and plots without an accelerator. The first three require the environment with PyTorch, NumPy, pandas, SciPy and tokenizers. Rendering uses the Python environment with matplotlib.

```sh
python -B -m unittest discover -s experiments/interpreter_study -t .
python -B -m experiments.interpreter_study.behaviors
python -B -m experiments.interpreter_study.analysis
python -B -m experiments.interpreter_study.figures
```

The analysis reads completed runs only. It checks file hashes for arrays with recorded digests. The raw observation unit in exact query arrays is law, query, position, with positions in chronological order. Logs are natural until converted explicitly into decades. For small subjects, array order is intervention, teacher, outcome. Each evaluation writes the matching reference, teacher IDs and case names. Qwen stores event counts and per-response losses. Scheduled pilots evaluating fewer than twenty prompts are excluded from the behavior table.

## Interpreting cost

[accounting.py](accounting.py) estimates dense matrix work with two floating-point operations per multiply-accumulate and three passes through trainable matrix operations. Native replay is a forward pass only. The detailed fraction omits the input gradient for native key/value projections and the weight gradient of a frozen vocabulary basis. The earlier simple three-pass estimate is retained alongside it. The estimates include all three roles, attention over complete masked tensors, vocabulary groups, the top-level history operations, the full vocabulary projection when used, and all visible and hidden positions. Embedding lookup, normalization, nonlinearities, optimizer, cache construction, validation and sampling overhead are excluded. Loosely equating this work to running time would ignore arithmetic intensity and hardware differences. Timings from training include setup, development checks and checkpoint writes. Steady-state microbenchmarks are separate.
