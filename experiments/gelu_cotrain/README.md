# Co-training and rare-pair edits

Train a randomly initialized GELU-1L language model alongside a masked interpreter. The subject learns next-token prediction on Pile. The interpreter sees interleaved real inputs and greedy winners with causal native states. [The ordinary update](optimize.py) detaches the subject states and labels before fitting the interpreter.

[The rate experiment](rate_train.py) starts four matched runs. One trains without a rate loss. One differentiates through a frozen interpreter reading live subject activations. Two use teacher-forced subject likelihoods with prompts selected uniformly or by the backward proposal. [The objective](rate_gradient.py) keeps proposal weights fixed during differentiation. [The event definition](rate_events.py) specifies the held-out bigrams, aliases and controls.

These Modal jobs require an existing Pile bank on the selected volume at `prefix-prism/gelu-2l-pile-100k-full-windows-v1-gelu1-winners/`. The [loader](data.py) expects 100 numbered shards of 1,000 windows each with 1,024 token IDs and a 32-byte document hash per window. It screens complete windows and assigns roles by document. This external research bank is separate from the downloadable PosteriorBench corpus.

From the repository root, with Modal configured and `RATE_VOLUME` pointing to the prepared volume, each of these commands starts paid GPU work.

```sh
python -m experiments.gelu_cotrain.modal_train
python -m experiments.gelu_cotrain.rate_modal
```

Inspect the [recorded learning curves and settings](../../results/gelu). Use `--resume` only with the matching configuration and after the original worker stops.
