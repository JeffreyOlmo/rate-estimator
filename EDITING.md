# Rate edits

## Start with a deterministic n-gram edit

Use the [standalone editor](NGRAM.md) to fit custom events, refit one of four Qwen cases, or import a saved experiment. Output-only is the default. Add `--arm joint` to a preset fit to include the final MLP. The CPU demo works with the base install.

```sh
python -m pip install -e .
rate-estimator edit ngram demo --out runs/demo-edit.safetensors
rate-estimator edit ngram check runs/demo-edit.safetensors
```

The remaining procedures reproduce the historical comparisons or address classifier-defined events. They are independent of the standalone editor.

## Comparison setup

Run from the clone root with `python -m pip install -e '.[qwen,analysis,modal]'`. Prepare the model and prompt banks with `rate-estimator assets`. Use `RATE_DATA` to override the default `data/` folder. Each command with `--launch` starts paid Modal work. Other stages below run locally. Run each sequence in order. Use a clean output location for a new replication. The tracked [reports](results) are separate from locally generated files in `artifacts/`.

## Reproducing the prefix comparisons

This protocol fixes the empirical opening distribution throughout an edit. It measures the probability of the requested continuation at a fixed position. Use the [published estimator](README.md#use-the-pretrained-estimator) with the pinned Qwen subject and prompt banks prepared above. Setting `RATE_MIRROR` sends the verified shards to the two posterior-guided jobs without requiring a training volume. Keep the same directory for both jobs.

```sh
rate-estimator checkpoint
export RATE_MIRROR="$PWD/runs/mirror"
```

The published estimator uses step 76,288. The historical comparison used step 20,480, so proposals and results can differ. To use your own trained mirror instead, unset `RATE_MIRROR` and point `RATE_VOLUME` at its training volume. The launcher reads the best snapshot in the active restart slot.

```sh
rate-estimator edit prefix panel --launch
rate-estimator edit prefix launch --launch
rate-estimator edit prefix report
rate-estimator edit prefix launch_rare --launch
rate-estimator edit prefix rare_report
rate-estimator edit prefix launch_natural --launch
rate-estimator edit prefix natural_report
rate-estimator edit prefix launch_exact --launch
rate-estimator edit prefix exact_report
```

- [Common pair](experiments/qwen_rate_edit/README.md). Combine output probabilities with inverse scores for the two input tokens. Mix in 15% of the training law. Use self-normalized weights and subject gradients to solve for a final MLP projection change. The panel collects sufficient statistics from 21 million disjoint archive rows. The code checks reference counts before the replay.
- [Rare targets](results/qwen-rate-edit-20261215/rare/README.md). Compare three less frequent pairs of completions, including a three-token case. Inspect held-out rate changes on unseen openings.
- [Natural gradients](results/qwen-rate-edit-20261215/natural/README.md). Use the damped Fisher operator and refine the coefficients to satisfy the rate constraints. Measure drift at other positions and on unprotected endings.
- [Deterministic optimization](results/qwen-rate-edit-20261215/exact/README.md). Compare separate output rows with a joint readout and internal edit. Recompute gradients and curvature against exact finite training mixtures. Check the true nonlinear constraints after each update. Exactness concerns that finite objective. The held-out panel measures transfer.

Inspect the generated `artifacts/qwen-rate-edit-20261215/` directory for per-case manifests, replay arrays and matrix files. The [first intervention](experiments/qwen_rate_edit/README.md#files-and-use) saves an FP32 matrix replacement. The output-row experiments untie selected output rows while keeping input embeddings fixed. Use the matching replay code for each method.

## Full-response classifier rates

This experiment lets the opening distribution change. It measures seven fixed classifiers over full sampled text ending at the first stop or 50 tokens. It uses the same public assets and a separate set of positive trajectory samples. It can run without a trained mirror.

```sh
rate-estimator edit classifier panel --launch
rate-estimator edit classifier train
rate-estimator edit classifier evaluate
rate-estimator edit classifier launch --launch
rate-estimator edit classifier learned
rate-estimator edit classifier check
rate-estimator edit classifier figure
```

The primary estimator combines a table of openings with conditional behavior frequencies. The edit uses likelihood ratios of positive trajectories and a damped Fisher solve with two protected behaviors. The supplemental learned predictor is evaluated separately. The checker recomputes labels from new generations using paired randomness. [Method](experiments/pb_classifier_edit/README.md) · [Forecasts and independent check](results/pb-classifier-edit-20261215/README.md)

The optional [whole-model experiment](experiments/pb_classifier_edit/whole_model.md) targets a tenfold increase and compares edits across all text weights with a matched final-projection edit. The target is a design choice. The [1.94× result](results/pb-classifier-edit-20261215/README.md) comes from the separate final-projection trial with a twofold target. After preparing the classifier banks and predictions, run the comparison and verify both the reconstructed weights and the sampled responses.

```sh
rate-estimator edit classifier launch_wide --launch
rate-estimator edit classifier check_wide
```

## Other subject interventions

[Co-training on Pile](experiments/gelu_cotrain/README.md) compares gradient sources during training. The [controlled-subject experiments](experiments/interpreter_study/LAB.md) measure how accurately an interpreter predicts changes in a frozen evaluation. Those checks distinguish access to live weights from isolated scoring.
