# Will Qwen say “large” in its answer about the Tokyo Skytree?

The prompt is **“Who is the mascot for the Tokyo Skytree?”** The word “large” is absent from the prompt. We ask whether Qwen3.5-0.8B emits the token ` large` (ID 3349, including its leading space) at least once among the first 50 reply tokens.

The estimator at checkpoint 1,600 predicts **44.05747%**. Revealing the first token and running the estimator 49 more steps gives a forecast of **45.50762%**, averaged over every possible first token using Qwen’s own temperature-1 probabilities. Both forecasts concern the same 50-token window.

| Quantity | Value |
|---|---:|
| Parent forecast after 50 estimator steps, $q$ | 0.440574676877 |
| Mean of the 49-step child forecasts, $B$ | 0.455076244412 |
| Signed propagation discrepancy, $q-B$ | -0.014501567534 |
| Binary cross-entropy of the parent against the child mixture | 0.689531131088 nats |
| Excess cross-entropy, $\mathrm{kl}(B\Vert q)$ | 0.000425686312 nats |

## How the calculation works

Qwen assigns **89.82%** of its first-token probability to `The` (ID 760). After that opening, the estimator gives ` large` a **46.24%** chance of occurring before the deadline. This branch contributes **41.533 percentage points** to the average $B$.

At the prompt $h$, let $p_u$ be Qwen’s probability of emitting first token $u$. For each of the 248,320 vocabulary IDs, compute a child value $C_u$. Set it to one for ID 3349, since the first token already satisfies the query. Set it to zero for a stop token. For each other ID, append it to $h$, run 49 estimator steps, then read the terminal head for ID 3349. The exact sum over these branches gives the first propagation term without sampling any replies.

$$
B=\sum_u p_u C_u,\qquad d_0=q-B.
$$

## What this proves

The parent forecast is **1.45016 percentage points below** the weighted child forecast. To bound the true occurrence rate $r$, let $r_u$ denote Qwen’s true conditional rate after first token $u$. The law of total probability gives

$$
q-r=(q-B)+\sum_u p_u(C_u-r_u).
$$

The first term is measured above. The second is the weighted error in the child forecasts. A factor-of-two guarantee against overprediction would require $r\ge q/2=0.22028734$. Equivalently, the remaining signed error must satisfy $\sum_u p_u(C_u-r_u)\le B-q/2=0.23478891$. The first-token check leaves that condition open. [General theorem and proof](../../cotrained_rate_estimator_certificate.md)

## Reproduce the arithmetic

From the repository root, run the following command.

```sh
python3 docs/examples/tokyo-skytree/verify.py
```

The verifier uses only the Python standard library. It checks both table hashes, enumerates each token ID once, verifies the hit and stop conventions, and sums the saved binary floating-point values as **exact rational numbers**. It prints the exact fraction for $B$ and the two losses in nats. The branch table uses one little-endian `<fd` record per token ID in order. Each record holds the Qwen root softmax weight (float32), then the child forecast (float64). The verifier normalizes the weights by their sum. [Branch table](native-children.bin.gz) · [Inputs and exact fractions](native-root.json) · [Verifier](verify.py)

The second table gives a separate check using Qwen’s own outputs at the first two positions. Each `<dd` row gives the conditional probability of a hit by token two and the conditional probability of stopping without a hit by then. A hit by two is also a hit by 50. Stopping without a hit by two precludes a later hit. These facts give a direct, coarse interval for $r$. The verifier prints it separately. The stored ratios use float64 sums of up to 248,320 nonnegative float32 weights. The verifier widens the interval by $10^{-10}$ per side for this arithmetic ($248{,}320\cdot 2^{-53}<3\cdot10^{-11}$). [Second-token table](two-position.bin.gz)

**Model evaluations.** The computation used the width-512 child-distilled checkpoint at step 1,600, which had the best validation score when selected. Qwen used its full next-token softmax at temperature 1, with thinking off. We evaluated in float32 and cached the common prompt. Across 96 direct, uncached prefix checks, the largest absolute difference in the child forecast was 7.88e-06. The saved rows for these checks use the direct evaluations. The exact arithmetic above is relative to the published numerical table. The checkpoint hash and subject revision identify the original model evaluations. Re-running the estimator forwards requires those checkpoint weights. [Rollout and terminal readout](../../../rate_estimator/rollout.py) · [Pinned Qwen model](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
