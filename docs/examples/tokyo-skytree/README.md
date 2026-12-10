# Will Qwen emit a paragraph break in a 50-token answer?

Ask Qwen3.5-0.8B **“Who is the mascot for the Tokyo Skytree?”** The event is that a reply contains token 271, two newline characters (`\n\n`), at least once among the first 50 emitted tokens. This scores the exact token ID. Other tokenizations can produce the same visible whitespace. Newlines in the prompt do not count.

The terminal estimator assigns this event **55.75083%**. If we reveal one real token first, then give the estimator 49 steps to predict the same event, its average answer is **72.22619%**. We calculated that average over **all 248,320 first-token IDs**, weighted by Qwen’s own temperature-1 softmax. No sampled reply enters either number.

| Quantity for the double-newline token | Value |
|---|---:|
| Parent forecast after 50 estimator steps, $q$ | 0.557508312985 |
| Mean of the 49-step child forecasts, $B$ | 0.722261911554 |
| Signed propagation discrepancy, $q-B$ | -0.164753598569 |
| Binary cross-entropy of the parent against the child mixture | 0.648450843167 nats |
| Excess cross-entropy, $\mathrm{kl}(B\Vert q)$ | 0.057646524428 nats |

## Where the change comes from

Qwen assigns **89.82%** of its first-token probability to `The` (ID 760). Given that opening, the estimator puts the chance of a double newline before the deadline at **72.97%**. This one branch explains much of the movement away from the parent forecast. The sum also includes each of the other first tokens.

Let $h$ be the fixed chat-formatted prompt, $p_u$ Qwen’s probability of emitting $u$ next, and $C_u$ the forecast after appending $u$. If $u$ is token 271, set $C_u=1$ because the event has already happened. If $u$ is a stop token, set $C_u=0$. Otherwise run the estimator 49 steps on $hu$ and query the terminal head with token 271. Then

$$
B=\sum_u p_u C_u,\qquad d_0=q-B.
$$

The signed error at this first propagation step is **−16.47536 percentage points**. To see exactly what that says about the model’s true 50-token occurrence rate $r$, let $r_u$ be the true conditional rate after first token $u$. The law of total probability gives $r=\sum_u p_u r_u$, so

$$
q-r=(q-B)+\sum_u p_u(C_u-r_u).
$$

The table evaluates the first term. A guarantee for $r$ also requires an upper or lower bound on the weighted child errors, depending on which side of $r$ is claimed. For instance, $r\ge 0.60$ follows if the children overpredict by at most $B-0.60=0.12226191$ on average. The branch calculation alone leaves that condition open. [General theorem and proof](../../cotrained_rate_estimator_certificate.md)

## Reproduce the arithmetic

From the repository root, run the following command.

```sh
python3 docs/examples/tokyo-skytree/verify.py
```

The verifier uses only the Python standard library. It checks both table hashes, enumerates each token ID once, verifies the hit and stop conventions, and sums the saved binary floating-point values as **exact rational numbers**. It prints the exact fraction for $B$ and the two losses in nats. The branch table uses one little-endian `<fd` record per token ID in order. Each record holds the Qwen root softmax weight (float32), then the child forecast (float64). The verifier normalizes the weights by their sum. [Branch table](native-children.bin.gz) · [Inputs and exact fractions](native-root.json) · [Verifier](verify.py)

The second table gives a separate check using Qwen’s own outputs at the first two positions. Each `<dd` row gives the conditional probability of a hit by token two and the conditional probability of stopping without a hit by then. A hit by two is also a hit by 50. Stopping without a hit by two precludes a later hit. These facts give a direct, coarse interval for $r$. The verifier prints it separately. The stored ratios use float64 sums of up to 248,320 nonnegative float32 weights. The verifier widens the interval by $10^{-10}$ per side for this arithmetic ($248{,}320\cdot 2^{-53}<3\cdot10^{-11}$). [Second-token table](two-position.bin.gz)

**Model evaluations.** The computation used the width-512 child-distilled checkpoint at step 1,600, which had the best validation score when selected. Qwen used its full next-token softmax at temperature 1, with thinking off. We evaluated in float32 and cached the common prompt. Across 96 direct, uncached prefix checks, the largest absolute difference in a screened child forecast was 3.26e-06. The saved rows for these checks use the direct evaluations. The exact arithmetic above is relative to the published numerical table. The checkpoint hash and subject revision identify the original model evaluations. Re-running the estimator forwards requires those checkpoint weights. [Rollout and terminal readout](../../../rate_estimator/rollout.py) · [Pinned Qwen model](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
