# Identities for bidirectional rate estimation

December 14, 2026 · Companion to [Bidirectional rate estimation by masking inputs and outputs](bidirectional_gap_training.md)

The same masked predictor can estimate an output probability, infer the inputs that produce it, and predict how that probability changes under a new input law. These estimates must agree in specific ways. The identities below give evaluation checks without adding any training losses.

## Setup and masks

Fix the subject, greedy tie-breaking rule and input law $D$. Let $X=(X_1,\ldots,X_n)\sim D$ and let $Y=(Y_1,\ldots,Y_m)=M(X)$ be the first $m$ greedy tokens. The arguments work for any fixed prefix length. Use natural logs throughout and divide by $\log 2$ for bits. Write $p$ for true probabilities and $q$ for model predictions.

Each row below uses one contiguous hidden tail per segment, allowing either tail to be empty. All positions beyond the stated visible prefixes remain masked. Use only native activations permitted by that mask.

| Quantity to read | Visible input | Visible output | Scored position |
|---|---|---|---|
| Forward factor $q_F(y_j\mid y_{<j})$ | None | $y_{<j}$ | $Y_j$ |
| Posterior factor $q_B(x_i\mid x_{<i},y)$ | $x_{<i}$ | $y_{1:m}$ | $X_i$ |
| Prior prediction $q_0(x_i\mid x_{<i})$ | $x_{<i}$ | None | $X_i$ |
| Posterior marginal $q(x_i\mid y)$ | None | $y_{1:m}$ | $X_i$ |
| Local conditional for the information matrix | $x_{<i}$ | $y_{<j}$ | $X_i$ or $Y_j$ |

Define $q_F(y)$ and $q_B(x\mid y)$ by multiplying the corresponding factors in increasing position order. These are normalized chain distributions even if the model's other masked conditionals disagree with them. The subscripts identify two ways of querying the **same two-stack estimator**. Each prediction uses both stacks.

## 1. The same surprisal from either direction

For an event $E=\{Y=y\}$ with $p(y)>0$, Bayes' rule gives

$$
p(x\mid y)=\frac{D(x)\,\mathbf 1\{M(x)=y\}}{p(y)}.
$$

For **every** compatible input with $D(x)>0$, the ratio $p(x\mid y)/D(x)$ is constant. Factoring both sides into token conditionals gives

$$
\boxed{
-\sum_{j=1}^m\log p(y_j\mid y_{<j})
=-\log p(y)
=\sum_{i=1}^n\log
\frac{p(x_i\mid x_{<i},y)}{D(x_i\mid x_{<i})}
}
$$

Averaging over compatible inputs yields

$$
-\log p(y)=D_{\mathrm{KL}}\big(p(X\mid y)\,\|\,D\big).
$$

**Check.** On a held-out pair $(x,y)$ compare $-\log q_F(y)$ with $\log q_B(x\mid y)-\log D(x)$. For repeated winners, measure the spread of the second estimate across inputs. The true spread is zero. Agreement is necessary but cannot certify that both estimates are correct.

Using a learned prior $q_0$ instead of $D$ still tests internal consistency, but mixes in prior error. An impossible event has no conditional input distribution. The posterior identity cannot diagnose a true zero on its own.

## 2. An error bound without exact output rates

Measure **sums of token losses per trajectory**, averaged over matched draws from the same input law.

$$
L_F=\mathbb E[-\log q_F(Y)],\qquad
L_B=\mathbb E[-\log q_B(X\mid Y)].
$$

Determinism gives $H(X,Y)=H(X)=H(Y)+H(X\mid Y)$. Subtracting these entropies from the two cross-entropies gives

$$
\begin{aligned}
\Delta &= L_F+L_B-H(X)\\
&= D_{\mathrm{KL}}\big(p_Y\,\|\,q_F\big)
+\mathbb E_{y\sim p_Y}
D_{\mathrm{KL}}\big(p_{X\mid y}\,\|\,q_B(\cdot\mid y)\big).
\end{aligned}
$$

Equivalently, $\Delta$ is the joint KL divergence from the true execution distribution to $q_F(y)q_B(x\mid y)$. It is also the mean signed difference between the two surprisal estimates in Section 1.

$$
\boxed{D_{\mathrm{KL}}(p_Y\|q_F)\leq\Delta}
\qquad
\boxed{H(X)-L_B\leq H(Y)\leq L_F}
$$

The width of the entropy interval is exactly $\Delta$. The bound uses the **true input entropy**. Substituting the model's prior cross-entropy would subtract its prior KL error and could invalidate the bound.

**Evaluation.** With known $D$, average the paired values

$$
d(x,y)=-\log q_F(y)-\log q_B(x\mid y)+\log D(x).
$$

Report sampling uncertainty over independent trajectories. Individual values and finite-sample means can be negative. The population bound concerns average forward KL and can be small even when a particular rare rate is badly wrong.

**ARC filtering.** Compute this separately for each law. If the original law is $D_0$ and the entire-trajectory filter retains event $R$, the evaluation law is $D(x)=D_0(x)/P_{D_0}(R)$ on retained prompts. Using $\log D_0(x)$ in the paired value omits the correction $-\log P_{D_0}(R)$. If that normalization is unavailable, label the uncorrected diagnostic accordingly and withhold the bound. A deliberately selected panel of rare outputs also needs appropriate reweighting before it represents the law.

## 3. How the backward prediction responds to a change of law

Keep the subject fixed. Suppose $D'$ assigns mass only where $D$ does and $P_D(E)>0$. Changing measure inside the event gives

$$
\boxed{
\frac{P_{D'}(E)}{P_D(E)}
=\mathbb E_{X\sim D(\cdot\mid E)}
\left[\frac{D'(X)}{D(X)}\right]
}
$$

For example, multiply the weight of prompts satisfying $A=\{X_i=a\}$ by $k>0$, then renormalize. The new rate is determined by two scalar probabilities.

$$
\frac{P_{D'}(E)}{P_D(E)}
=\frac{1+(k-1)P_D(A\mid E)}
       {1+(k-1)P_D(A)}.
$$

The estimator can read the numerator's probability by masking all inputs, revealing the event prefix and querying position $i$. If $P_D(A)=0.1$, $P_D(A\mid E)=0.5$ and $k=10$, the event becomes $5.5/1.9\approx2.89$ times as likely.

More generally, let $D_\theta(x)=D(x)e^{\theta f(x)}/Z(\theta)$. Differentiate the log of the event-restricted sum and subtract the derivative of $\log Z(\theta)$.

$$
\boxed{
\frac{\partial}{\partial\theta}\log P_{D_\theta}(E)
=\mathbb E_{D_\theta}[f(X)\mid E]-\mathbb E_{D_\theta}[f(X)]
}
$$

**Check.** On a small law, reweight one token at a time and compare the rate ratio predicted from the original posterior with the exact reweighted rate ratio. If the estimator accepts both laws, also compare its two forward scores. A single-position tilt needs one marginal. A tilt involving several inputs generally needs their joint posterior.

## 4. Where output information comes from

Since $H(Y\mid X)=0$, the mutual-information chain rule gives

$$
H(Y)=I(X;Y)=\sum_i I(X_i;Y\mid X_{<i}).
$$

For each input position, the drop in output uncertainty after revealing that input equals the drop in input uncertainty after revealing the output.

$$
\begin{aligned}
I(X_i;Y\mid X_{<i})
&=H(Y\mid X_{<i})-H(Y\mid X_{\leq i})\\
&=H(X_i\mid X_{<i})-H(X_i\mid X_{<i},Y).
\end{aligned}
$$

Expand the output side into positions to obtain an $n\times m$ matrix

$$
I_{ij}=I(X_i;Y_j\mid X_{<i},Y_{<j}),
\qquad \sum_{i,j} I_{ij}=H(Y).
$$

For $C_{ij}=(X_{<i},Y_{<j})$, the same entry can be measured in two directions.

$$
I_{ij}
=\mathbb E\log\frac{p(Y_j\mid C_{ij},X_i)}{p(Y_j\mid C_{ij})}
=\mathbb E\log\frac{p(X_i\mid C_{ij},Y_j)}{p(X_i\mid C_{ij})}.
$$

**Check.** Score one masked cell, then reveal one extra input token or one extra output token. Average the paired log-probability improvements across held-out trajectories. With learned probabilities the two matrices can disagree, have negative entries or fail to sum to the true entropy. Compare the forward and backward matrices separately. The allocation depends on reveal order. It measures predictive dependence and does not establish a causal effect of changing a token.

### Why vary the gap length?

Let $A$ and $B$ be independent uniform strings of 12 decimal digits, including leading zeros. The subject emits a marker exactly when $A=B$. Its rate is $10^{-12}$. Conditional on the marker, each string separately remains uniform. Every single-digit posterior marginal is unchanged.

Revealing $A$ makes $B$ certain under the marker. The event carries $12\log 10$ nats, about 39.86 bits, entirely in the relationship between the two strings. That is the surprisal of the positive event, not the average entropy of the binary marker. Varying the observed prefix exposes this dependence. It does not by itself supply examples of an event absent from training.

## 5. What activation attention can contribute

For a fixed deterministic subject, suppose the permitted native activations $A$ are a function of the visible evidence $C$ alone. For any hidden target $T$,

$$
H(T\mid C,A)=H(T\mid C),\qquad I(T;A\mid C)=0.
$$

The Bayes-optimal predictor already has the same information. A finite estimator may benefit substantially from reusing features the subject has computed. Compare activation attention against a token-only model at matched compute and data. At law-only inference the prompt-dependent native tape is unavailable, so any benefit there must transfer through learning or other permitted context. The equality need not hold if the subject varies and its identity is absent from $C$.
