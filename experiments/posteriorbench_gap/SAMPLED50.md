# Full 50-token PosteriorBench responses

## Shared 15-prompt run with 64 random masks per record

The [Modal launcher](modal_multi.py) uses the 15 training prompts from the archived [PosteriorBench split](../../artifacts/qwen-operator/main/source.json). Its five held-out prompts stay separate. The estimator shares both 24-layer stacks and the vocabulary head across prompts. A learned offset identifies each prompt distribution. Both discovery draws come from that same prompt.

Within each prompt, [the sampler](fixed_masks.py) makes 64 independently shuffled passes through the retained training records. Each visit gets an independent random count and subset of hidden positions across the whole 50-token response. Identical masks can recur by chance. Each of the three receiver roles uses the same mask for that visit. The cache uses the longest visible causal prefix required for each record across its 64 masks. Later positions stay inaccessible on visits with shorter visible prefixes.

With seed 6157 the 38,208 training records yield 2,445,312 masked examples in 38,208 batches of 64. A batch belongs to one prompt. Training uses the mean hidden-token cross-entropy per example. The best checkpoint minimizes mean development loss across the 15 prompts. Each prefix frequency uses the held-out count for its own prompt as the denominator.

The shared run writes its mask counts and digests to `mask_budget.json` on the Modal volume. Its checkpoints store the mask cursors, sampler states, prompt order and model configuration. Use a fresh name for a new fit. The optional `--steps` flag selects the earlier sampling scheme with replacement.

### Faster shared training

For a new 64-mask run I recommend **`--engine graph`**. It keeps FP32 training and uses a CUDA graph for the forward and backward passes. The launch command below starts a new paid Modal run. Accelerated runs get a separate folder by default.

~~~sh
python -m experiments.posteriorbench_gap.modal_multi --masks-per-record 64 --engine graph
~~~

The default `dense` preserves the original procedure. [Checkpoint continuation](continuous.py) reads the recorded engine and treats a missing field as `dense`. The three faster modes preserve the prompt order, mask stream, discovery samples, three receiver roles, mean loss per mask, update count, learning rate schedule, dev selection and law-only scoring.

The original trainer sends all rows padded to the longest visible prefix in the batch and repeats each native vector for the three roles. With the fixed 64-mask plan this amounts to 76,720,704 positions transferred for 6,333,506 visible positions. [Packed replay](training_speed.py) sends only the visible vectors. At each layer the model computes native keys and values once per visible position per direction. Each receiver still has its own query and attention output. The graph uses 448 slots, covering the largest batch in this plan (414 visible positions). Empty or larger batches use ordinary execution without truncation.

Two synthetic benchmarks used the same model dimensions, sampler distribution, prompt order and optimizer. Each mode ran eight warm-up and 48 timed updates of 64 examples. Times include gathering CPU states, transfers, forward, backward, clipping and AdamW. They exclude Qwen replay preparation, graph setup, validation, checkpoint writes and final evaluation.

| Engine | A10 ms/update | A10G ms/update | A10G peak allocation | Largest A10G loss difference from dense |
|---|---:|---:|---:|---:|
| `dense` | 208.5 | 219.5 | 6.52 GB | 0 |
| `packed` | 170.9 | 208.6 | 3.38 GB | 0.00000191 |
| `graph` | 165.8 | 152.6 | 3.43 GB | 0.00000191 |
| `graph-bf16` | — | 125.2 | 2.61 GB | 0.000392 |

FP32 graph replay saved an estimated 27–43 minutes of update time over 38,208 steps by extrapolating each benchmark separately. The [benchmark](benchmark_speed.py) uses synthetic inputs and does not mount training volumes. Repeating it incurs GPU charges. These measurements do not establish time to a target dev loss.

The mixed-precision mode uses BF16 autocast in the model forward pass and FP32 for vocabulary probabilities, loss, parameters, optimizer state and evaluation. On three archived width-64 batches with real Qwen states, I compared the graph loss formulation on CPU with the original loss. Relative gradient error was below 0.000001 in FP32 and 0.0064–0.0123 with BF16. These checks measure local numerical differences. Long-run accuracy and stability with BF16 remain unverified.

## Original single-prompt experiment

Use the full recorded temperature-one samples from `wc_0055`. The fixed 22-token prompt defines the law. Positions 1 and 2 of the recorded response are the uncertain inputs $X$. Positions 3 through 50 form the sampled continuation $Y$. Every response token is eligible for masked-token cross-entropy. The [earlier greedy pilot](README.md) supplies only the causal states of the first two sampled tokens.

## Population

The seed and row assignment match the pilot. Screen the entire prompt and recorded response for the excluded adjacent pair before using any part. Require a complete 50-token record. This conditions the estimates on having reached the horizon. The 78 early stops receive no padding or imputed outputs.

| Split | Draws in pilot | Complete recorded responses |
|---|---:|---:|
| Discovery | 256 | 249 |
| Train | 2,560 | 2,507 |
| Development | 256 | 251 |
| Test | 1,024 | 1,011 |

Fresh fits use two independent 24-layer stacks, four heads, three receiver roles and [random masks across all 50 tokens](../../sequence_rates/notes/random_order_masking.md). Draw the number of hidden tokens uniformly from 1 through 50, select that many positions uniformly without replacement and average vocabulary cross-entropy over those positions. Both stacks receive the resulting gradient. Repeated inputs keep all their sampled outcomes.

Subject attention is causal in the forward stack and anticausal in the backward stack. Both stacks stop before the first hidden token $g$. At position $i$, backward step $t$ reads Qwen block $25-t$ at positions $i\le j<g$. Older checkpoints retain their saved layout.

To avoid allocating an activation tensor for every position of every row, `sampled.py` replays the deterministic mask and row samplers first. It groups required prefixes by length and runs Qwen on the corresponding recorded tokens. It stores only the extra post-block vectors after position two. Padding to a bucket boundary uses later recorded tokens. Causality and the visibility check prevent their states from reaching the estimator. The two common input states come from the original verified bank, matched by split and original row ID and checked against token identity. The sparse cache is tied to the seed, batch and training horizon. Missing entries cause an error. Rebuild the plan for a different sample stream or additional training.

## Scoring and model selection

The main question is the marginal probability of a continuation prefix starting at response token three. The isolated estimator sees the law and earlier query tokens. It never reads test trajectories, peer messages or native activations while producing those probabilities. Score the full response by the equally valid joint factorization

$$
q(X,Y)=q(Y)\,q(X_1\mid Y)\,q(X_2\mid X_1,Y).
$$

Both extra factors use the isolated model without activations. Report the 48-token marginal score separately from the 50-token joint score.

At development checks, use two fixed positions 24 tokens apart on each of 251 randomly ordered dev trajectories. Average loss within each of the 48 positions, then give positions equal weight. This panel reduces validation cost. Only this development estimate selects the best checkpoint. The test pass evaluates **all 48 output factors and both input factors on every test row**. `paths.pt` stores the bank indices, all cumulative continuation log rates, the two conditional input log probabilities and each joint log rate. `metrics.json` summarizes each output prefix length and the full response. `events.csv` and the live dashboard track lengths 1, 2 and 3.

## Stochastic inverse audit

For an event $E$ at a given output depth let $h(x)$ be the frequency of $E$ among *all* held-out occurrences of input pair $x$. The test reference is $p=\sum_xD(x)h(x)$. A given pair can have multiple continuations. The inverse audit enumerates the test input support for the first three continuation depths, independently of direct scoring.

For each draw, propose $x$ from the same defensive mixture $Q$ used in the pilot. Draw one outcome with probability $h(x)$ of success. Its contribution is $D(x)\mathbf 1_E/Q(x)$. The relative variance is

$$
\frac{1}{p^2}\sum_x\frac{D(x)^2h(x)}{Q(x)}-1.
$$

The variance includes random continuation sampling even given X. The joint KL check uses $H(X,Y_{1:k})$ computed from empirical joint counts. Reducing this entropy to $H(X)$ would assume determinism. All inverse-audit guarantees and empirical frequencies apply to this finite held-out distribution only.

## Run with random masks

Use the pinned assets and the verified pilot bank described in the [pilot instructions](README.md). Choose a fresh destination. The live dashboard discovers subfolders of the pilot directory. The input-frequency graphic in that dashboard describes the original 4,096-row pilot. Use the table above for the 50-token population.

```sh
src="${RATE_DATA:-data}"
pilot=artifacts/posteriorbench-gap-wc0055-v1
out="$pilot/sampled50-permutation"
py=python
"$py" -m experiments.posteriorbench_gap.sampled \
  --source "$src" --pilot "$pilot/bank.pt" --out "$out" --steps 2048 --batch 4

"$py" -m experiments.posteriorbench_gap.train --bank "$out/bank.pt" \
  --out "$out/permutation-2048" --mode permutation --steps 2048 --interval 128 --batch 4
"$py" -m experiments.posteriorbench_gap.evaluate --bank "$out/bank.pt" --run "$out/permutation-2048"
"$py" -m experiments.posteriorbench_gap.score --run "$out/permutation-2048" 364 279 25358
```

Use `--full-response` and supply all 50 IDs in original order to score a joint response. The ordinary scorer accepts up to 48 continuation token IDs. Use log probabilities for long strings.
