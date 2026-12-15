# Random masking trains the estimator in every reveal order

The subject runs once, in its usual causal order. A **reveal order** specifies which facts about the completed execution we give the [bidirectional estimator](bidirectional_gap_training.md) first. The estimator can forecast an output from an input, infer the input from the output, or alternate between the two. Every order gives a way to assign a probability to the **same execution**.

There is a distribution over masks for which one pass of mean hidden-token cross-entropy is an unbiased estimate of the per-token negative log likelihood averaged over all reveal orders. This is the order-agnostic training argument of [Uria, Murray and Larochelle (2014), §3, equations 7–12](https://proceedings.mlr.press/v32/uria14.pdf). Here the variables are the input and output tokens of a subject model.

## 1. One execution, three ways to explain its probability

Let $X_1,X_2,X_3$ be independent bits, each one with probability $0.1$. The subject emits $Y=1$ exactly when all three inputs are one. Consider the execution $(1,1,1,1)$. Each factor below is the true probability of the next revealed value given all preceding reveals.

| Reveal order | Factors | Joint probability |
|---|---|---:|
| $X_1,X_2,X_3,Y$ | $0.1 \times 0.1 \times 0.1 \times 1$ | $0.001$ |
| $Y,X_1,X_2,X_3$ | $0.001 \times 1 \times 1 \times 1$ | $0.001$ |
| $X_2,Y,X_1,X_3$ | $0.1 \times 0.01 \times 1 \times 1$ | $0.001$ |

In the first order, predicting $Y$ requires evaluating the subject's rule on a known input. In the second, predicting $Y$ requires averaging that rule over every possible input. After seeing $Y=1$, the estimator can infer the entire input. In the third order, seeing $X_2=1$ leaves two unknown bits to average over. The mask at that point is $\bigl(\cdot,1,\cdot\bigr)$ on the input, with the output hidden. A single input gap cannot express it.

The location of the surprise changes across orders. Its total stays fixed for the true distribution. A learned estimator can get the first product right and still predict $0.02$ for the unconditional probability of $Y=1$. Sharing parameters gives the model a way to reuse the rule across questions. It does not enforce the averaging operation.

Noncontiguous masks can remove shortcuts. Suppose all inputs are hidden and $Y=(A,B,A)$. When predicting the first $A$, revealing the last token allows copying. Hiding the whole output asks for the marginal of $A$. The mask $(\cdot,B,\cdot)$ hides both copies while preserving $B$, which directly tests what the estimator learned about $P(A\mid B)$.

## 2. What each order models

Fix a subject, an input law and the lengths. Let $S=(X_{1:n},Y_{1:m})\sim P$ and let $L=n+m$ count maskable positions. Exclude any permanently visible context from $L$. Use the isolated receiver and sample executions by occurrence. For filtered data, $P$ is the distribution of retained executions. The argument allows either greedy or sampled outputs.

Write $q_{\theta,i}(a\mid s_V)$ for the model's probability of token $a$ at hidden position $i$ when the positions in $V$ are visible. The model sees the position labels, mask, law and permitted native activations. Those activations must be computable from the visible evidence alone. For a causal subject, stop the native tape before the first hidden token. Keep tokens at their original positions. Both stacks answer every query.

**Backward attention to subject activations is anticausal.** The backward query at $i$ reads only subject positions $j\ge i$ within the permitted prefix, in reverse subject-layer order. The forward query reads $j\le i$ within the same prefix. The [activation masks](bidirectional_gap_training.md#which-subject-activations-are-available) apply before the two directions exchange messages.

For a permutation $\pi$ of the $L$ positions, let $V_k^\pi=\{\pi_1,\ldots,\pi_k\}$. Define

$$
Q_\theta^\pi(s)=
\prod_{k=0}^{L-1}
q_{\theta,\pi_{k+1}}(s_{\pi_{k+1}}\mid s_{V_k^\pi}).
$$

Each $Q_\theta^\pi$ is a normalized joint distribution. Sum over the last revealed token and its factor sums to one. Repeat back to the first token. Equivalently, we could generate an execution by sampling one token from the estimator, revealing it and repeating in order $\pi$. During training we reveal the values from the actual execution.

The order that reveals all outputs left to right and then all inputs left to right gives $Q_\theta^\pi(x,y)=q_F(y)q_B(x\mid y)$. Its joint error splits exactly into the two tasks from the [rate identities](bidirectional_rate_identities.md).

$$
D_{\rm KL}(P\Vert Q_\theta^\pi)
=D_{\rm KL}(P_Y\Vert q_F)
+\mathbb E_{y\sim P_Y}D_{\rm KL}(P_{X\mid y}\Vert q_B(\cdot\mid y)).
$$

More generally, put any subset of positions first. The first part of that chain models their marginal distribution. The rest models the conditional distribution of everything else given those positions.

## 3. The one-pass identity

Independently of the execution, draw $k$ uniformly from $0,\ldots,L-1$. Choose $V$ uniformly among the $k$-element subsets of **all** input and output positions together. Run the estimator once and average vocabulary cross-entropy over every hidden position.

$$
\mathcal L_{\rm mask}=
\mathbb E_{S,k,V}\left[
\frac{1}{L-k}\sum_{i\notin V}
-\log q_{\theta,i}(S_i\mid S_V)
\right].
$$

**Theorem.** For a uniform random permutation $\pi$ independent of $S$,

$$
\boxed{\displaystyle
\mathcal L_{\rm mask}=
\frac1L\mathbb E_{\pi,S}[-\log Q_\theta^\pi(S)]}
\qquad
\boxed{\displaystyle
L\mathcal L_{\rm mask}-H(P)=
\mathbb E_\pi D_{\rm KL}(P\Vert Q_\theta^\pi).}
$$

**Proof.** Expand the negative log product into a sum. Dividing by $L$ is equivalent to selecting a uniform step $k+1$ and scoring its next token. For a fixed $k$, the first $k$ positions of a uniform permutation form a uniform subset $V$. Conditional on that set, every remaining position is equally likely to be next. The predictor sees the same evidence regardless of how $V$ was reached. Thus the conditional expectation of the next-token loss is exactly the mean over the $L-k$ predictions from one pass. Averaging gives the first equality. Subtracting the entropy of $P$ from each order's joint cross-entropy gives the second. $\square$

For example, after revealing only $X_2$ in the example above, the model predicts $X_1,X_3,Y$. Their three losses average over three possible choices of what to reveal next. Multiplying their probabilities would incorrectly assume conditional independence. After a reveal, the next prediction uses a new mask.

## 4. What “every order” guarantees

If the excess loss is zero, every order gives the true joint distribution, since each KL term is nonnegative and every order has positive probability. Conversely, if every order gives $P$, the excess loss is zero. This is equivalent to getting every one-token conditional right on evidence of positive probability. For any such query, choose an order that reveals exactly its evidence first and its target next.

At finite error, orders may [disagree](bidirectional_math.md#4-when-do-all-masked-predictions-describe-one-joint-distribution). The loss averages log probabilities across orders. A small average can coexist with a large error in the order used for scoring. Also, remasking a trajectory creates new questions about that draw. It supplies no new occurrences of a withheld event.

A local check compares two ways to reveal hidden tokens $i$ and $j$ after observing $C$. A coherent joint distribution satisfies

$$
q_i(a\mid C)\,q_j(b\mid C,S_i=a)
=
q_j(b\mid C)\,q_i(a\mid C,S_j=b).
$$

Random masks give all four questions positive training probability. If the equality holds on every reachable context, swapping adjacent reveals preserves the product, so all reveal orders agree.

The distinction matters for sequence rates. The weight on one particular visible set $V$ of size $k$ and one particular next token $i$ is

$$
b(V,i)=\frac{1}{L\binom{L}{k}(L-k)}.
$$

For a 50-token execution, the law-only query for $Y_1$ gets $1/2{,}500$ of the loss. The query for $Y_3$ given only $Y_1,Y_2$ gets $1/2{,}940{,}000$. These are direct loss coefficients. They leave open how much the model learns from other questions.

Fresh fits use this random-subset objective on every draw. Both stacks predict every hidden position together. Forward scoring and posterior inference specify how to query the trained estimator. Neither receives a reserved fraction of training masks.

Scattered masks can make nearby context informative while shortening the visible subject prefix. For example, a visible token after a gap can help with local syntax even though its native contextual activation is unavailable. Evaluate law-only rates and posterior inference separately to see how well this training transfers.

**Sampling detail.** Uniformly choosing the number of visible tokens is essential to giving every step equal weight. An equivalent sampler draws a fresh masking probability $\rho$ uniformly on $[0,1]$, hides positions independently with that probability and redraws both $\rho$ and the mask if nothing was hidden. Before rejection, the probability of hiding exactly $h$ tokens is $\binom Lh\int_0^1\rho^h(1-\rho)^{L-h}\,d\rho=1/(L+1)$. A fixed masking probability of $1/2$ would concentrate draws near the middle of the chain.
