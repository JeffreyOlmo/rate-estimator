# Edit two n-gram rates and protect a third

Use the **output-only edit** as the starting point for n-grams. It changes a few rows of the output projection while leaving the input embeddings fixed. The change applies at every position, even when a history looks nothing like the examples used for fitting.

## One-minute example

Run these commands from a checkout with Python 3.11 or 3.12. Use a new output path for each edit. The demo runs on CPU with a small model whose input and output weights are tied.

```sh
python -m pip install -e .
rate-estimator edit ngram demo --out runs/demo.safetensors
rate-estimator edit ngram check runs/demo.safetensors
```

Look for `replay.ratios` close to `[1.5, 0.7, 1.0, 1.0]`. The first event rises by 50%, the second falls by 30%, and the control and shared prefix stay fixed. The check reloads the patch and runs the model before and after the edit. These four numbers always follow the same order.

## Fit your own events

The [example file](examples/ngram.json) contains a weighted set of histories, three continuations and two requested multipliers. The leading spaces matter.

```json
{
  "histories": [
    "To learn more, start with",
    "For more details, see",
    "I recommend reading"
  ],
  "weights": [2, 1, 1],
  "events": [" a guide", " a fascinating", " a list"],
  "factors": [1.5, 0.7]
}
```

Install the model dependencies. For the pinned Qwen3.5-0.8B, run `rate-estimator assets` once to populate `data/`, or set `RATE_DATA` to an existing verified asset directory. The asset download includes the PosteriorBench banks and uses several GB. Custom fits on an existing local Transformers model can skip that download and pass `--model /path/to/model` on both commands.

```sh
python -m pip install -e '.[qwen]'
rate-estimator assets
rate-estimator edit ngram fit --spec examples/ngram.json --out runs/guide.safetensors
rate-estimator edit ngram check runs/guide.safetensors --histories examples/ngram.json
```

The second command after fitting measures the same histories. For a transfer check, replace the file after `--histories` with a separate JSON object containing new `histories` and optional `weights`. The patch supplies the event IDs. Each history ends immediately before the event. The model never resamples those inputs.

- The three events must have a shared, nonempty token prefix and three different single-token endings. Currently every editable token ID must be distinct, including prefix tokens.
- Strings are encoded separately with no chat template, BOS or other special tokens added. For exact control, pass histories as lists of token IDs and replace `events` with `"prefix": [264], "endings": [8214, 25450, 1103]` for the Qwen example.
- Weights are positive counts or masses. Omitting them gives each record equal weight. Targets apply to marginal probabilities over these histories. Individual histories can move by quite different amounts.
- The two new probabilities and the protected ending must fit inside the protected prefix mass. A failure to restore the constraints stops the fit before it writes a patch. Try smaller multipliers if the request is infeasible.
- Use a single-device causal LM in evaluation mode with a floating-point linear output head and unmodified logits. The solver forms a dense FP64 Fisher of dimension `editable rows × hidden width`. Its memory cost grows quadratically in that dimension. A CUDA GPU is recommended at Qwen scale. Lower `--batch-size` to reduce forward-pass memory.

## Apply a patch in Python

```python
from rate_estimator import NgramEdit, load_qwen, measure_ngram

model = load_qwen("data")
edit = NgramEdit.load("runs/guide.safetensors")
histories = [[760, 264], [921, 471]]
query = dict(prefix=edit.info["prefix"], endings=edit.info["endings"])
before = measure_ngram(model, histories, **query)
with edit.applied(model):
    after = measure_ngram(model, histories, **query)
print([q / p for p, q in zip(before, after)])
```

These two illustrative token histories differ from the fit. The four ratios can therefore differ from the requested training multipliers. The pinned loader exposes a text scorer with FP32 final projection and readout. For a compatible Transformers causal LM you already have, use its own tokenizer and `model.eval()`. Its usual forward and generation calls can run inside the same scope.

```python
from rate_estimator import fit_ngram

# Reuse the two histories and event IDs above.
edit = fit_ngram(model, histories, **query, factors=[1.5, 0.7], weights=[2, 1])
edit.save("runs/custom.safetensors")
```

The patch stores FP32 row changes, token IDs, fit information and tensor hashes. Loading checks the stored tensor hashes. Application checks the projection dimensions, selected base rows and bias. The Qwen presets also check the original last MLP. Use the same checkpoint and tokenizer throughout. Row checks alone cannot identify every other weight in a custom model. The context manager removes its hooks on normal exit and on exceptions. Use one edit at a time on an unshared model instance. Saving the base model inside the scope does not serialize hooks. Save the edit with `edit.save(...)`.

## Refit a published case

Once the assets are ready, a single fit reads the pinned Qwen weights and training banks. It needs no mirror checkpoint, earlier edit, evaluation panel or cloud volume. The [presets](experiments/qwen_rate_edit/ngram_presets.json) contain the original four absolute training constraints per case. Override the two target multipliers with `--factors 1.5 0.7` to set a new goal and protect the freshly measured control and prefix.

```sh
rate-estimator edit ngram fit --case stress --device cuda --out runs/stress.safetensors
rate-estimator edit ngram check runs/stress.safetensors --split train
rate-estimator edit ngram check runs/stress.safetensors --split test
```

Use `--arm joint` to also edit the last MLP down projection. Joint fitting needs substantially more memory for the full vocabulary matrices. The original comparison used an H100. For one **paid** Modal fit, install `.[qwen,modal]`, configure Modal and add `--launch` to the preset fit command. It returns the patch to the requested local path and stops. Cloud execution is opt-in.

The test command averages over the native test split with occurrence weights within prompt and equal weight across prompts. The much larger historical replay used a disjoint panel pooled by occurrence. Expect different estimates. The [original comparison pipeline](EDITING.md#reproducing-the-prefix-comparisons) also reconstructs previous edits and measures KL across 733,440 fixed histories.

### Use an existing experiment without refitting

If you have the original `result.json` and `edited.safetensors`, point the converter at their folder. It verifies all four stored tensors and exports just the selected intervention. This step needs no model, dataset or GPU.

```sh
rate-estimator edit ngram convert artifacts/qwen-rate-edit-20261215/exact/stress --out runs/imported.safetensors
```

The Python equivalent is `from_experiment(folder, arm="output")` from `rate_estimator`. Both routes accept `joint` as the alternative arm. The converted weights match the original bundle exactly. New output fits add a final nonlinear restoration and FP32 feasibility check, so their tensors can differ slightly from the historical output snapshot. Git contains code and aggregate results. Generate or import the weight files locally.

## What the experiments measured

The historical [comparison table](results/qwen-rate-edit-20261215/exact/comparison.csv) separates the previous natural gradient, output-only and joint arms. The two target changes and KL reduction below refer to **output-only**. Each neighboring count uses the same 1,000 highest-rate unprotected endings under the original model.

| Case | First and second events | Protected ending | Output-only changes | KL reduction | Neighbors moving over 10%, previous → output → joint |
| --- | --- | --- | ---: | ---: | ---: |
| `tools` | a guide / a fascinating | a list | +81.6%, −25.4% | 85.1% | 14 → 0 → 0 |
| `phones` | a first / a recent | a classic | +35.3%, −35.9% | 91.1% | 5 → 0 → 0 |
| `stress` | a purple violin / a purple submarine | a purple galaxy | +48.6%, −29.6% | 99.95% | 301 → 0 → 0 |
| `common` | a structured / a comprehensive | a simple | +49.2%, −55.0% | 11.0% | 234 → 191 → 190 |

Across the three rare pairs, the number of neighboring rates moving over 10% fell **from 320 to zero** under either new method. The comparison covered 3,000 neighbors. Output-only had lower mean next-token total variation than joint in every case. The phones contrast weakened on held-out data, and the common pair still moved many unrelated endings. KL measures local next-token drift on fixed histories. These experiments leave free-running behavior and transfer to classifier-defined events open.

## How fitting works

For each input history, multiply the model probabilities along the forced prefix and each possible ending. Average those products over the input law to get the three event rates. The fourth rate is the marginal probability of the shared prefix. The [solver](experiments/qwen_rate_edit/exact.py) minimizes forward KL plus row penalties under four log-rate constraints. It recomputes the gradient and categorical Fisher at each step and corrects the nonlinear rate residuals. The full softmax denominator includes every vocabulary entry. Combining the unchanged entries into one group is exact for this row update.

For custom events the KL contexts consist of each input and its forced prefix steps, weighted by original reach probability. The four Qwen presets use the original 15,609 contexts, including observed off-path histories. Joint fitting adds the full final MLP gradient and projects curvature onto adaptive directions plus the editable rows. Feasibility on the training law does not certify global optimality. The [full report](results/qwen-rate-edit-20261215/exact/README.md) details the larger held-out panel, weighting and limits.
