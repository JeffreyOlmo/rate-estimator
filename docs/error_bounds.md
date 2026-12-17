# From next-token prediction error to a rate bound

For a fixed causal prefix let the actual logits be $z$ and the predicted logits be $z+e$. Let $p$ and $q$ denote the two softmax distributions. For any token $a$,

$$
\log(q_a/p_a) = e_a - \log\mathbb E_{v\sim p}\exp(e_v).
$$

Adding the same constant to all entries of $e$ has no effect. The logarithm lies between the smallest and largest entries of $e$. Thus each token's absolute log error is bounded by the range of the error vector. Adding these ranges over forward reveals bounds the absolute log error of a positive sequence probability. A total at most $\log 2$ suffices for a factor of two.

## Frozen vocabulary head

Suppose the true and predicted logits share a vocabulary matrix $W$ and differ through hidden states $h$ and $\hat h$. The range is bounded by

$$
\max_{u,v} \|W_u-W_v\|_2\,\|\hat h-h\|_2.
$$

For a specified token $a$ one can instead use a known radius $r\geq\|\hat h-h\|_2$ and the predicted distribution. Expressing the true logits as a correction to the prediction gives

$$
|\log(p_a/q_a)|\leq
\log\mathbb E_{v\sim q}\exp(r\|W_v-W_a\|_2).
$$

The upper bound follows from Cauchy–Schwarz. For the opposite sign apply Jensen's inequality to the log moment generating function. Both results permit entirely unknown directions of the hidden error. If the head changes, the error must also include the contribution of the changed matrix.

## What transfers to a new prompt?

A measured radius at an evaluated prefix is retrospective. Suppose an independently justified metric $d$ and constant $K$ make the hidden error field $f=\hat h-h$ Lipschitz. Then observations at prefixes $x_j$ imply

$$
\|f(x)\|_2 \leq \min_j \left(\|f(x_j)\|_2 + Kd(x,x_j)\right).
$$

An empirical slope on observed pairs can refute a proposed constant. It cannot establish an upper bound over unseen pairs. The [finite supervision theorem](qwen_grid_bounds.md) gives an alternative based on a specified function class.

For a common context distribution, pointwise probability bounds with the same multiplier survive averaging by monotonicity. An average log error across sampled contexts alone does not give this conclusion. For a deterministic greedy rule, whole sequences can have zero mass. Use the [support analysis](greedy_support_audit.md) for that case.
