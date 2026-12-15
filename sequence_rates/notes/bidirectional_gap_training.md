# Bidirectional rate estimation by masking inputs and outputs

December 14, 2026 · Research proposal

**Train two transformers to reconstruct every hidden token in a subject model’s execution.** One reads left to right and the other reads right to left. They exchange information at every layer. The only supervised targets are the actual input tokens and output tokens behind a single random mask.

At inference, hide the entire input and reveal the requested continuation one token at a time. The model’s ordinary vocabulary predictions give the factors of the sequence rate.

The [companion mathematical note](bidirectional_rate_identities.md) derives two ways to estimate surprisal, an aggregate error bound, and checks for rate sensitivity and information across positions.

## 1. One execution, many questions

Draw an input $X_{1:n}$ from a law $D$. Run the frozen causal subject $M$ to generate $m$ tokens $Y_{1:m}$ under the decoding policy being studied. Keep the matched sequence $S=(X_{1:n},Y_{1:m})$ and its native activations. The same objective applies to greedy and sampled outputs.

**Sample across all $N=n+m$ positions together.** Draw the number of hidden positions $h$ uniformly from $1,\ldots,N$. Then choose a uniform $h$-element subset $G$ to hide. Keep tokens at their original positions. Each nonempty mask has probability

$$
P(G)=\frac{1}{N\binom{N}{|G|}}.
$$

For four inputs and four outputs, all 255 nonempty masks are possible. Each dot below is a prediction target.

~~~text
                          Inputs     Outputs
Complete execution        A B C D    E F G H

Infer missing inputs      A . . D    E F G H
Infer missing outputs     A B C D    E . . H
Infer both                A . . D    E . . H
Infer an input posterior  . . . .    E F G H
Score G given E F         . . . .    E F . .
Score the first token     . . . .    . . . .
Scattered evidence        . B . D    . F . H
~~~

The same sampler can ask for a forward forecast, an input posterior or reconstruction from scattered evidence. For example, if the output is $(A,B,A)$, hiding both copies of $A$ while revealing $B$ lets the estimator learn their dependence without copying the answer from another position.

In the third row, the estimator predicts **B, C, F and G** in the same pass. Each prediction conditions on the same visible evidence. No prediction receives another hidden token’s realized value. Revealing another token simply selects a different mask. This single rule replaces separate assisted and unassisted passes.

## 2. Architecture

Maintain a forward state and a backward state at **every position**, including every missing position. Encode position, input versus output, and observed versus missing. Visible positions carry their token identity. Hidden positions start from learned mask representations. The forward stream also receives the input law, which the backward stream can learn about through their exchanges.

~~~text
                          Prompt             Continuation
Visible evidence        A   ·   ·   D        E   ·   ·   H

Forward                 →   →   →   →        →   →   →   →
                        ↕   ↕   ↕   ↕        ↕   ↕   ↕   ↕
Backward                ←   ←   ←   ←        ←   ←   ←   ←
~~~

The two stacks have the same block design and **entirely separate trainable weights**. They mirror the subject’s depth in opposite orders. With $L$ subject blocks, forward step $t$ corresponds to block $t$ and backward step $t$ to block $L+1-t$.

- **Forward self-attention** is causal. Each position can read its own and earlier forward states.
- **Backward self-attention** is anticausal. Each position can read its own and later backward states.
- **Native activation attention** gives both stacks independent, direct reads of permitted subject activations. At step $t$, forward queries read block $t$ at their own or earlier positions. Backward queries read block $L+1-t$ at their own or later positions. Both restrict native keys to the fully visible prefix before the first gap.
- **Bidirectional cross-attention** exchanges messages after the local updates at every step, including the first and last. Both streams can reason about the same gap.

At step $t$, let $U_t$ and $V_t$ be the forward and backward states after their local updates. Both exchanges read these pre-exchange states.

$$
\begin{aligned}
F_t &= U_t+\operatorname{Attn}^{F}_t(U_t,V_t,V_t),\\
B_t &= V_t+\operatorname{Attn}^{B}_t(V_t,U_t,U_t).
\end{aligned}
$$

The updates run simultaneously. After the exchange, both streams can contain information from either side of a gap. This is intentional. The mask limits which facts enter the computation. The directional attention patterns determine how those facts propagate.

A vocabulary readout combines the final forward and backward states at each masked position. The hidden states are free to learn which distinctions matter, how to represent uncertainty, and what information to send in each direction.

### Which subject activations are available?

**The subject interface for this version is attention to activations.** The estimator never reads the subject’s parameter matrices directly. Attention to weights is a possible future experiment.

A visible token and its native contextual activation have different visibility rules. Let $g=\min G$ be the first hidden position. A causal subject’s activation at position $j$ is available only for $j<g$. Both stacks intersect that condition with their own attention direction.

| Query at position $i$, step $t$ | Subject block | Allowed subject keys $j$ |
|---|---:|---|
| Forward, causal | $t$ | $j\le i$ and $j<g$ |
| Backward, anticausal | $L+1-t$ | $i\le j<g$ |

For example, if $A,B$ are visible and $C$ is hidden, the backward query at $A$ can read subject states at $A$ and $B$. The query at $B$ can read only $B$. At and after $C$, the backward stack has no direct subject keys. It can still use later visible token identities and messages from the forward stack.

For example, in the third row above, D, E and H are visible token identities. Their contextual activations incorporate B and C, so those activations stay hidden. The backward stack can still read the visible identities using its own token representations. With the entire prompt hidden, the law-only scorer receives no prompt-dependent native activations, even at visible output positions.

Apply this restriction before either stream reads a native state. Never exchange messages between different masks of the same target execution. A useful test is to change hidden tokens and their dependent activations while holding visible evidence fixed. All prediction logits must stay unchanged.

## 3. One training loss

Write $E_G$ for the law, the mask, observed tokens and permitted activations. Train on the mean full-vocabulary cross-entropy over **all** hidden positions.

$$
\boxed{
\mathcal L(\theta_F,\theta_B)=
\mathbb E_{S,G}\left[
-\frac{1}{|G|}\sum_{t\in G}
\log p_\theta(S_t\mid E_G,t)
\right].
}
$$

The target at each position is its value in the recorded execution. Both stacks contribute to every prediction and learn from this one loss. A mask can contain only input targets, only output targets or both. No separate weights are assigned by direction.

Sample trajectories by occurrence. At fixed evidence, averaging the one-token losses over matching occurrences gives the same cross-entropy as using their count-weighted conditional vocabulary distribution. One execution thus supplies a stochastic training example. Reusing it under different masks creates different questions about the same draw.

This loss averages the per-token negative log likelihood over [all reveal orders](random_order_masking.md). Each position has expected weight $1/N$. For two inputs and 48 outputs, input reconstruction therefore accounts for 4% of the expected token weight. The backward stack also receives gradients from output predictions.

## 4. Sequence rates at inference

To score a requested continuation $s_{1:r}$, keep all $n$ prompt positions hidden. At step $d$, show only $s_{<d}$ and hide output positions $d$ through $m$. Read the probability assigned to $s_d$ at the first hidden output position.

| Prompt | Output evidence | Probability read out |
|---|---|---|
| · · · · | · · · · | $p_\theta(E\mid D)$ |
| · · · · | E · · · | $p_\theta(F\mid D,E)$ |
| · · · · | E F · · | $p_\theta(G\mid D,E,F)$ |
| · · · · | E F G · | $p_\theta(H\mid D,E,F,G)$ |

Add the log probabilities by the chain rule.

$$
\log \widehat P_D(Y_{1:r}=s_{1:r}) =
\sum_{d=1}^{r}\log p_\theta(s_d\mid D,s_{<d}).
$$

Each pass predicts every hidden position, but those predictions are conditional marginals given the same evidence. Multiplying them from one pass would assume conditional independence. Revealing one more query token at each step lets the next prediction account for it.

## Appendix · ARC experiment

Use the [width-64 two-group marker procedure](../README.md#arc-sequence-prefix-estimator) as the reference. Keep the eight original prompt laws and lengths, 32 greedy steps continuing through EOS, count-weighted vocabulary supervision and the three receiver roles (prefix-visible, peer-only and isolated law-only). Keep independent discovery histories separate from the matched target execution. Evaluate sequence rates with the isolated law-only receiver.

Filter the adjacent trigger across the entire native trajectory in each split before constructing tables or exposing traces, including across the prompt–continuation boundary. Reserve exact marker rates for evaluation.

The central empirical question is whether training on all these conditional prediction problems improves law-only sequence rates at matched compute. Compare against training the same architecture on scoring masks alone. Report held-out sequence log loss and rare-event calibration separately. A second comparison can remove native activation attention to measure how much it contributes.
