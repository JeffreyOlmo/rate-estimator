# Rate estimator

Estimate the distribution of a frozen subject model’s next greedy winner under a corpus distribution. The supplied experiment trains a width-256 estimator on Pile windows with recorded GELU-2L pretrainer activations and an ARC GELU-1L subject.

### What one training example means

An example is a whole window. At cut `t`, the estimator sees native activations through input token `t`. The label is the subject’s greedy winner **after the next real input token**. Every window of length `T` therefore supplies `T − 1` supervised predictions. When several training windows share an exact prefix, their winner counts define the empirical target. The document-hash split happens before counting.

Histories train in groups. Each estimator layer can attend to native activations available by its serial depth and to peer histories at the same or earlier time. The objective combines all-cut cross-entropy with an auxiliary loss for predicting the state after peer communication. Importance sampling favors groups with high recent cross-entropy. The inverse draw-probability correction preserves the uniform candidate-group objective. The corpus supplies the frequencies; the pretrainer supplies activations.

### Run locally

Use Python 3.10 or newer. From this checkout:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e .
rate-estimator configs/text.json
```

For the text example, supply `documents.jsonl` with one JSON object per line, e.g. `{"text":"…"}`. Use enough distinct documents for at least one group in each split. The tokenizer creates full nonoverlapping windows inside each document and drops incomplete tails. Set the model IDs and optional revisions in the config. The tokenizer and both models must agree on token IDs. Relative corpus and model paths resolve from the working directory.

For recorded activations, point `corpus` at a directory with a manifest containing a common `window` length and an ordered list of shard filenames in `parts`. Each safetensors shard holds integer `tokens[N,T]`, uint8 `document_sha256[N,32]`, and, for a recorded pretrainer, `activations[N,T,layer,feature]`. The hash must identify the original document across all its windows. Use immutable inputs and pinned model revisions for reproducible runs.

### Run the Pile experiment on Modal

```sh
pip install -e '.[modal]'
modal run --detach run_modal.py --config configs/pile-width256.json
```

The launcher mounts the existing research volume at `/results`. The example config names the recorded corpus and directory containing the native `subject.pt`. Model weights, corpora, and training outputs are external to this repository. For another workspace, change the volume binding to one holding those inputs. For local native-GELU runs, also install the optional ARC dependencies and its pinned transformer implementation:

```sh
pip install -e '.[arc]'
pip install --no-deps git+https://github.com/alignment-research-center/low-probability-estimation.git@acad4a70523032eeb85439b5a22e921eaab1cceb
```

### Checkpoints and evaluation

Local outputs go to `runs/<run>/` (`--output` overrides the parent). Modal uses `/results/rate-estimator/<run>/`. Use `--resume` with the same configuration to continue from `latest.pt`, including the optimizer and group sampler. Increase `updates` to extend a fixed-budget run. Zero selects the held-out CE plateau rule. Each run saves a manifest, training and validation histories, pooled and position-level calibration, and the lowest held-out CE checkpoint as `best.pt`.

Held-out CE scores each observed winner occurrence. Pooled within-2× accuracy counts each eligible token type once, with minimum observed counts of one, five, or ten. A single observed winner gives a noisy reference for a rare token.

### Verify

```sh
python -m unittest discover -s tests
```

The offline tests construct tiny causal models and a text corpus, train and resume the estimator, count supervised positions, and check the causal mask and empirical prefix targets.
