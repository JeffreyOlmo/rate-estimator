# What does a bidirectional masked estimator learn?

The [two-stack proposal](bidirectional_gap_training.md) gives us three things we can study separately. The masks determine which statistical questions receive supervision. The exchanges between stacks determine how evidence can interact. At evaluation, the same predictor can answer several questions about one event, giving us ways to check and combine its answers.

Section 1 gives an example where a single backward question changes the sample requirement for a rare rate by seven orders of magnitude. Section 3 gives a mask sampling rule. Section 6 gives an unbiased estimator that can be accurate even when the direct rate and the backward proposal are each poor in isolation.

## Setup

Use the [notation of the rate identities](bidirectional_rate_identities.md). A prompt $X_{1:n}\sim D$ produces a deterministic greedy continuation $Y_{1:m}=M(X)$. A mask $G$ hides one interval in each segment, either possibly empty. Write $C$ for the visible evidence, including the law, mask and permitted native states. Use the isolated receiver throughout. All logs are natural unless specified.

Let $q_t(a\mid C)$ be the vocabulary prediction for a hidden token $t$. Both transformer stacks contribute to each prediction. The forward rate $q_F(y)$ and backward proposal $q_B(x\mid y)$ refer to **orders of asking questions**. Neither quantity is assigned to an individual transformer by the loss.

Fix the law used in each calculation. Filtering entire trajectories changes the law to $D_0(\cdot\mid R)$ where $R$ denotes retention. A withheld marker has zero probability under that law. Results about its positive original rate require separate evaluation under $D_0$. The examples below use synthetic subjects and require no marker labels or rates.

## 1. What masked reconstruction can teach beyond the rate

### An exponential advantage from one ordinary backward question

Consider a known family of deterministic subjects with an unknown shared predicate $b$. Draw a fair bit $U$ and $d$ independent uniform integers $V_1,\ldots,V_d$ from 1 to 100, all independent. The predicate accepts a fixed unknown subset of the integers. Write $\theta=P(b(V)=1)$. The prompt is $(U,V_1,\ldots,V_d)$ and the two output bits are

$$
Y_1=\prod_{i=1}^d b(V_i),\qquad Y_2=U\oplus b(V_1).
$$

We want $p=P(Y_1=1)=\theta^d$. The fair bit makes $Y_2$ independent of the entire vector of predicate values, so the output pair has law $\mathrm{Bernoulli}(\theta^d)\otimes\mathrm{Bernoulli}(1/2)$.

Now use a legal mask. Hide **all** inputs and $Y_1$, reveal only $Y_2$, and score the hidden input $U$. Since the fair bit also makes $Y_2$ independent of $b(V_1)$,

$$
\boxed{P(U\ne Y_2\mid Y_2)=\theta.}
$$

Every matched execution supplies an ordinary Bernoulli observation of the parameter we need. This term is present in the proposed vocabulary CE. It never conditions on a positive rare event. No native activations are required.

Take $d=12$ and suppose $\theta$ is either $0.10$ or $0.12$. The rates $10^{-12}$ and $8.9161\times10^{-12}$ have disjoint factor-of-two intervals.

| Information available from each independent execution | Executions for at least 95% probability of a factor-of-two estimate under either subject |
|---|---:|
| Output tokens alone, with the law and family known | At least 113,692,342,068 |
| Hidden input label $U$ with visible $Y_2$, with the same prior knowledge | At most 6,000 |

**Lower bound.** An accurate estimator distinguishes the two hypotheses, so some decision has probabilities that differ by at least $0.90$. Couple the two output samples using the same fair second bit and the same uniform random number to generate the first bit. They differ with probability $|0.12^{12}-0.10^{12}|$. The probability of any difference in $N$ executions is at most $N$ times this value. It must be at least $0.90$.

**Upper bound.** Choose the hypothesis with the lower summed log loss for predicting $U$ from $Y_2$, then return its $\theta^{12}$. Under either hypothesis the error is at most

$$
\left(\sqrt{0.10\cdot0.12}+\sqrt{0.90\cdot0.88}\right)^N.
$$

For example, under hypothesis zero, on sequences where the other likelihood is larger, $P_0(z)\leq\sqrt{P_0(z)P_1(z)}$. Sum over those sequences, extend to all sequences and factor the product. At 6,000 examples the bound is $0.0464$. The probability of seeing even one positive $Y_1$ under either subject is below $5.35\times10^{-8}$. For fixed distinct predicate rates, the upper bound is independent of $d$ while the output-only lower bound grows exponentially.

**What the proof buys.** The relationship $p=\theta^d$ is part of the assumed subject family. A learner that shares this parameter can use the backward evidence. Separate unconstrained logits can fit the common conditional and still put zero mass on $Y_1=1$. If the first output uses a different predicate, the transfer can disappear completely. The lower bound applies to learners observing only the output sequences, excluding any access to matched inputs, informative discovery traces or subject weights. A forward predictor given $U$ and asked to predict $Y_2$ also recovers the relationship. The extra information comes from the training questions. A simpler model could exploit the same supervision.

The sample statements use independent draws from the original law. A deliberately censored sample has a different distribution. For example conditioning on $Y_1=0$ changes the mismatch probability to $(\theta-\theta^d)/(1-\theta^d)$.

### Which individual masks carry information?

Let $X$ be $n$ independent fair bits and let $Y=AX+b$ over the field of two elements. Every token of $(X,Y)$ is an affine function $v_t^\top X+c_t$. Collect the coefficient rows of the visible tokens in $V$.

For every feasible mask and visible assignment,

$$
H(S_t\mid C=c)=
\begin{cases}
0 & v_t\in\operatorname{rowspan}(V),\\
\log 2 & \text{otherwise}.
\end{cases}
$$

**Proof.** The feasible prompts are a translate of the null space of $V$. A target row in the row span of $V$ is determined by the evidence. Otherwise some null vector flips the target while preserving all visible tokens. Adding the vector pairs equally likely prompts with opposite answers.

The same argument gives the probability of an output prefix. If $A_{1:r}x=y-b_{1:r}$ is consistent, its mass is $2^{-\operatorname{rank}(A_{1:r})}$. Otherwise its mass is zero.

This yields a clean separation of tasks.

- For any invertible $n\times n$ matrix $A$, every full output has probability $2^{-n}$. The entire family has identical output-only scoring conditionals. A model predicting fair bits is a perfect forward rate estimator for all of them.
- The input posterior given the full output is a point mass at $A^{-1}(y-b)$. A predictor using independent fair bits pays $n\log 2$ extra nats on that chain.
- With a mixed mask, the exact gain from revealing one extra token is one bit if its row brings the target into the span, and zero otherwise.

Thus mixed masks can distinguish subjects that are statistically indistinguishable to every law-only output query under the uniform law. To test whether the estimator learned something reusable, **change the input law**. For $Y=(X_1,X_2)$ versus $Y=(X_1,X_1\oplus X_2)$, independent inputs with $P(X_i=1)=0.1$ give $P(Y_2=1)$ of $0.10$ and $0.18$. Correct answers now require distinguishing the maps. Whether training transfers is empirical. Uniform training inputs alone cannot establish that it will.

This also explains a limitation of arbitrary masking. If a known parity involves three hidden fair bits and its value is the only constraint, every one of those bits is still marginally fair. Hiding only one makes it fully recoverable. The number of masks is a poor proxy for the number of informative conditional predictions.

## 2. A quantity that measures the need for interaction

At one hidden position let $L$ and $R$ denote the permitted evidence to its left and right. Hold the common context fixed. Consider an ablation with no exchange or other information path between sides, and separate arbitrary functions contributing additively to the logits,

$$
q(t\mid l,r)=\operatorname{softmax}_t\big(a_t(l)+b_t(r)\big).
$$

Let $P$ be the true distribution of $(L,R,T)$ and $P_2$ the maximum entropy distribution matching the three pairwise marginals $P_{LR},P_{LT},P_{RT}$. For finite alphabets the best excess log loss of this ablation is exactly

$$
\boxed{\inf_{a,b}\mathbb E_P[-\log q(T\mid L,R)]-H_P(T\mid L,R)
= H(P_2)-H(P).}
$$

**Proof.** The two logit terms depend on $(L,T)$ and $(R,T)$. The log normalizer depends on $(L,R)$. Thus every candidate has exactly the same loss under $P$ and $P_2$. Under $P_2$ the conditional entropy is attainable because the maximum entropy solution has log density $u(l,r)+a_t(l)+b_t(r)$ by Lagrange multipliers. For boundary cases mix $P$ with a vanishing amount of uniform noise and apply the positive case. The maximizing entropies converge by compactness and continuity, and the loss on the original distribution is at most the smoothed loss divided by the retained mixture weight. Finally, $H(L,R)$ cancels.

This is an operational use of the maximum entropy measure of higher-order dependence in [Schneidman, Still, Berry and Bialek](https://arxiv.org/abs/physics/0307072).

**A one-bit test.** Let the prompt be independent fair bits $A,B$, and the output be $Y=A\oplus B$. Reveal $A$ and $Y$ and mask $B$. Every pair is independent. The best additive prediction costs $\log 2$ nats. A predictor that combines the two pieces of evidence can approach zero loss. The gap is exactly one bit.

Compare additive fusion, a nonlinear head on concatenated final states, and exchange at every layer. The nonlinear head can solve XOR too. Its inclusion separates the value of interaction from the value of repeated exchanges. Enforce the same activation visibility in every arm. For the forward scoring masks all token evidence lies to the left of the scored token, so this particular information advantage is zero there. Gains in law-only scoring could still come from learned representations or additional computation.

## 3. How much of the loss directly trains each chain?

The [mask design follow-up](optimal_masking.md) extends this calculation to multiple event lengths, token weighting and rare-rate error.

Suppose masks are sampled independently of token values with probabilities $\pi_G$. Let $R_\pi$ be the population mean masked loss **minus its Bayes optimum**. The proposal averages the losses over the $|G|$ hidden tokens. Hence

$$
R_\pi=\sum_G\sum_{t\in G}\frac{\pi_G}{|G|}\,d_{G,t},
\qquad
d_{G,t}=\mathbb E_C\,D_{\rm KL}\!\left(P_t(\cdot\mid C)\,\|\,q_t(\cdot\mid C)\right).
$$

Take the path that reveals $Y_1,\ldots,Y_r$ and then $X_1,\ldots,X_n$, keeping the unused output tail hidden. Its $n+r$ masks $G_k$ are distinct and have sizes $g_k=n+m-k+1$. The [joint KL identity](bidirectional_rate_identities.md#2-an-error-bound-without-exact-output-rates) gives

$$
\Delta_r=D_{\rm KL}\!\left(P_{Y_{1:r},X}\,\|\,q_F q_B\right)
=\sum_k d_{G_k,t_k}
\leq \left(\max_k\frac{g_k}{\pi_{G_k}}\right)R_\pi.
$$

Only the next token $t_k$ contributes to the chain at each mask. This bound applies to the isolated receiver's own loss. An average over roles would also charge the inverse weight of that receiver.

**Optimal weighting for this bound.** Allocate probability $\alpha$ to these masks, and use the rest on other masks. Then

$$
\boxed{\pi_{G_k}=\alpha\frac{g_k}{\sum_j g_j},\qquad
\Delta_r\leq \frac{\sum_j g_j}{\alpha} R_\pi.}
$$

Indeed, if $g_k/\pi_{G_k}\leq K$ for every $k$, then $\alpha\geq\sum_k g_k/K$. The displayed allocation attains equality. The worst-case bound is sharp for unrestricted conditional tables by making just one scored prediction inaccurate. Shared parameters may transfer information between questions. This is a guarantee about direct supervision, with no claim of optimal training dynamics.

For $n=m=r=32$ there are 279,840 legal masks. Uniform mask sampling gives the 32 forward masks total probability $32/279840$. The coefficients of the **32 forward factors actually read out** sum to

$$
\frac{1}{279840}\sum_{g=33}^{64}\frac1g
=2.44924\times 10^{-6}.
$$

That is 2.45 parts per million of the objective. The corresponding backward factors receive 14.50 parts per million. These coefficients measure explicit loss weight. The effect on the gradients depends on the trained network. This example counts 32 maskable input positions. Use the actual number of maskable positions for each law.

| Sampling rule in this example | Worst-case multiplier on excess masked loss |
|---|---:|
| Uniform over all gap pairs | 17,909,760 |
| Half of masks on this path, weighted by gap size | 4,160 |
| All masks on this path, weighted by gap size | 2,080 |

For a different priority, such as first-token posterior inference, use the path for that event length. A backward mask with one revealed output and 31 hidden outputs is different from a backward mask with all 32 revealed. For a weighted average of paths, sample each mask in proportion to its size times the largest total demand on any one predicted coordinate at that mask. The same maximum-ratio argument applies because all hidden coordinates are trained together.

This calculation specializes the training and inference mismatch discussed by [Shih, Sadigh and Ermon](https://arxiv.org/abs/2205.13554) to two contiguous gaps with mean loss over all hidden tokens. The proposal already recommends oversampling scoring masks. The calculation specifies their relative weights for one criterion.

## 4. When do all masked predictions describe one joint distribution?

A **legal next reveal** removes either endpoint of either nonempty gap. All four choices can be available at once. Filling a strict interior position would leave two gaps in that segment. The architecture nonetheless predicts that token too.

Here is a necessary and sufficient test for this mask family. Assume normalized predictions, a fixed law and subject, and evidence that depends only on the visible positions and their values. Recompute allowed native evidence when revealing a token. Write $C+i_a$ for the resulting state after revealing token $i$ as $a$.

**Condition A.** For any two distinct available endpoints $i,j$ and values $a,b$, the following two products agree.

$$
q_i(a\mid C)q_j(b\mid C+i_a)
=q_j(b\mid C)q_i(a\mid C+j_b).
$$

**Condition B.** For each strict interior target $t$, choose one available endpoint $i$. Require for every $b$ that

$$
q_t(b\mid C)=\sum_a q_i(a\mid C)q_t(b\mid C+i_a).
$$

Impose both conditions at every evidence state reachable with positive probability under some legal reveal path from the fully hidden state. Use the products directly at zero probabilities.

**Theorem.** These conditions hold exactly when a joint distribution exists that gives the predicted one-token conditionals at all its positive-probability legal evidence states. This joint is unique.

**Proof.** Necessity follows from the chain rule and total probability. For sufficiency, define the mass of any full execution by multiplying predictions along one legal reveal order. This gives a normalized joint. Any legal order can be converted to any other by adjacent swaps. Move the desired first endpoint to the front. It was available at the start and remains available until selected. Each displaced endpoint is still available after that earlier reveal. Repeat on the remainder. Condition A preserves the path product at each swap, including when a prefix has mass zero.

Every legal mask can occur along such an order. Summing over the unobserved suffix of the order gives the mass of the evidence, so the joint gives the right next-endpoint conditionals. For an interior target, use induction on the number of hidden positions. Condition B expresses its prediction in terms of predictions with one fewer hidden position, which are already correct. This also proves uniqueness.

**Why both conditions matter.** Take three independent fair input bits. Give every endpoint query the correct answer, but predict $0.9$ for the middle bit when all three are hidden. Every reveal path gives the correct joint. The wrong middle marginal is visible to Condition B alone. This distinction comes specifically from training on all hidden positions while restricting each segment to one interval.

The adjacent-swap method is related to [Kim's analysis of order dependence in masked denoising](https://arxiv.org/abs/2605.09303). The two-interval restriction gives the extra interior check above.

### What would tie this joint to the subject?

It suffices to anchor one complete factorization. The input-first chain must give $D(x)$ and the subsequent output chain must give probability one to $M(x)$ for every $x$ in its support. Their joint is then $D(x)\mathbf 1\{y=M(x)\}$. Conditions A and B propagate that answer to every supported query. A different deterministic subject with the same input law also passes A and B. In a dormant region the unobserved input-to-output mapping is precisely the missing anchor.

For a fixed $(x,y_{1:r})$, just the cross-segment swaps have a convenient accounting identity. Let $C_{ij}=(x_{1:i},y_{1:j})$ with zero-based prefix lengths. Let $\delta_{ij}$ be the log of the product for revealing $Y_{j+1}$ then $X_{i+1}$ divided by that for the reverse order, evaluated at the specified values. For positive factors,

$$
\log\frac{q_F(y_{1:r})q_B(x\mid y_{1:r})}
{q_0(x)q_{\rm out}(y_{1:r}\mid x)}
=\sum_{i=0}^{n-1}\sum_{j=0}^{r-1}\delta_{ij}.
$$

Here $q_0$ is the learned prompt chain with no output shown, and $q_{\rm out}$ scores the output with the full prompt visible. Multiply the square ratios and every interior edge cancels. These are the two pointwise information gains of the [earlier identity](bidirectional_rate_identities.md#4-where-output-information-comes-from), subtracted before taking an expectation. A small mean difference can hide large opposite errors. Measure the signed sum and the absolute values separately. For a cheaper audit, sample individual squares.

## 5. Split rare-event error into failure to generate and inconsistency on successes

Let $E$ mean a specified output prefix, $p=D(E)>0$, $P_E=D(\cdot\mid E)$ and $Q=q_B(\cdot\mid E)$, with $E$ also denoting its prompt preimage. Set $\rho=Q(E)$ and assume $Q$ covers every success of positive $D$ mass. Restrict proposals to the support of $D$ and account for any renormalization in $Q$. Define, on successes,

$$
d(x)=\log\frac{q_F(E)Q(x)}{D(x)}.
$$

For a positive forward score, the exact identity is

$$
\boxed{\frac{q_F(E)}p=\frac{\mathbb E_{P_E}\exp d(X)}{\rho}.}
$$

Cancel $D(x)$ inside the sum to prove the identity. For the original masked proposal the previous section decomposes $d$ into the sum of the square discrepancies, $\log(q_0(x)/D(x))$, and $\log q_{\rm out}(E\mid x)$. If sampling changes the proposal, add $\log(Q(x)/q_B(x\mid E))$ wherever the two are positive. This separates disagreements between masks, input-law error and prediction with the whole prompt visible.

**A trap.** Even $d(x)=0$ on every successful prompt permits a tenfold overestimate if the proposal succeeds only 10% of the time. For example, put $0.1$ of the proposal on the correct posterior and the rest on failures, with $q_F(E)=10p\leq1$. Every successful example then passes the two-direction surprisal check exactly.

**A conditional rate bound.** If $|d(x)|\leq b$ on all successes, then $e^{-b}/\rho\le q_F(E)/p\le e^b/\rho$. A finite observed range does not establish this assumption. An unseen set of successes can carry most of the original probability.

**A variance bound independent of the absolute scale.** Write $w=\sup_E d-\inf_E d$. For the usual importance estimate $\widehat p$ from $N$ independent proposals,

$$
\boxed{\frac1{\rho}\leq
1+N\frac{\operatorname{Var}(\widehat p)}{p^2}
\leq \frac{\cosh^2(w/2)}{\rho}.}
$$

Indeed let $Q^+=Q(\cdot\mid E)$ and $V=\exp(-d(X))$ on successes. The middle quantity is $\mathbb E_{Q^+}[V^2]/(\rho\,\mathbb E_{Q^+}[V]^2)$. The lower bound follows from nonnegative variance. If $a\le V\le b$, then $V^2\le(a+b)V-ab$. Dividing the averaged inequality by the squared mean and maximizing over the mean gives $(a+b)^2/(4ab)=\cosh^2(w/2)$ when $b/a=e^w$.

An overall multiplicative error in $q_F$ shifts $d$ by a constant and leaves this variance bound unchanged. Hit rate measures how much proposal mass reaches successes. The spread measures how evenly the proposal covers them relative to the input law.

## 6. One estimator can use both directions on the same execution

The backward predictor can guide sampling through some input positions. The forward predictor can reduce the remaining variance at other positions. This is a specialization of [Jiang and Li's sequential doubly robust estimator](https://proceedings.mlr.press/v48/jiang16.html) to a deterministic prompt tree. It gives a separate evaluation procedure. The isolated forward score still uses only the law and requested output prefix.

Let $s_i=X_{1:i}$ and $s_0=\emptyset$. Write $h(s)=P_D(E\mid s)$. On a full prompt $h(X)=\mathbf1_E(X)$. Let $f(s)$ be any fixed estimate of $h(s)$. One choice is to score the requested output prefix with $s$ visible and the remaining prompt hidden, revealing output tokens in order. Each pass uses legal gaps. The proposal $Q$ reveals the requested output prefix and generates the input tokens in sequence.

For this version assume **full prompt coverage**, $Q(x)>0$ whenever $D(x)>0$, even on failures. One can use a mixture with $D$ and compute prefix probabilities under the actual mixture. Assume the same support for simplicity. Define

$$
W_i=\frac{D(s_i)}{Q(s_i)},\quad W_0=1,\qquad
\bar f(s)=\sum_a D(a\mid s)f(sa).
$$

For each sampled prompt replay the real subject to check the event. Return

$$
\boxed{Z=W_n\mathbf1_E(X)
-\sum_{i=1}^n\left[W_i f(s_i)-W_{i-1}\bar f(s_{i-1})\right].}
$$

**Why this works.** Given the parent $s_{i-1}$, the average of $W_i f(s_i)$ under $Q$ is exactly $W_{i-1}\bar f(s_{i-1})$. Every subtracted term has conditional mean zero. Hence $\mathbb E_Q Z=p$ for any fixed $f$, including a poorly calibrated one. Individual estimates can be negative.

Equivalently,

$$
Z=f(\emptyset)+\sum_{i=0}^{n-1}W_i\big[\bar f(s_i)-f(s_i)\big]
+W_n\big[\mathbf1_E(X)-f(X)\big].
$$

This starts with the direct forecast, corrects its failure to equal the average of its children, and corrects the final prediction against the subject. If $f=h$ all corrections in this expression vanish. If $f=0$ the estimator reduces to ordinary importance sampling.

### An exact division of labor

For a child $sa$ set $e(sa)=h(sa)-f(sa)$ and $u_s(a)=D(a\mid s)/Q(a\mid s)$. Then

$$
\boxed{
\operatorname{Var}_Q Z =
\sum_{i=1}^n
\mathbb E_Q\left[
W_{i-1}^2
\operatorname{Var}_{a\sim Q(\cdot\mid s_{i-1})}
\big(u_{s_{i-1}}(a)e(s_{i-1}a)\big)
\right].}
$$

**Proof.** $W_i h(s_i)$ is the conditional expectation under $Q$ of the raw importance estimate given $s_i$. Telescope its increments and subtract the corresponding centered increments for $f$. The resulting sum is $Z-p$. Each increment has conditional mean zero given the past. Cross terms between different steps therefore have expectation zero, giving the displayed sum.

The variance is zero exactly when $u_s(a)e(sa)$ is constant across children at every visited parent, up to null events. With $Q=D$, a common additive error across siblings costs nothing. With arbitrary $Q$, if $f(sa)=c_s h(sa)$ then the local variance is $(1-c_s)^2$ times the uncorrected local variance. A good proposal can handle one part of the tree while accurate forward reads handle another.

### Example with a 32-bit copy subject

Let $Y=X$ with independent fair bits and ask for 32 zeros. The true probability is $2^{-32}$. Consider two deliberately incomplete capabilities.

- The backward proposal produces a zero with probability $0.99$ at each of the first 16 positions and $0.5$ thereafter, independently.
- Use $f(s)=0$ through depth 16. At greater depths the forward predictor can handle the remaining short suffix exactly. It gives zero after any one, and $2^{-(32-|s|)}$ on an all-zero prefix.

The forward estimate at the root is zero. The backward proposal succeeds about once in 76,969 attempts. Yet every increment after depth 16 is canceled by the correction. The final result is just $W_{16}h(s_{16})$. This value is zero unless the first 16 bits are zero, in which case it is $2^{-32}/0.99^{16}$.

| Estimator | Relative variance per draw |
|---|---:|
| Ordinary sampling | $2^{32}-1$ |
| Backward importance sampling alone | $2^{16}/0.99^{16}-1\approx76{,}968$ |
| Forward corrections with ordinary sampling | $2^{16}-1=65{,}535$ |
| Backward proposal with forward corrections | $0.99^{-16}-1\approx0.1745$ |

This example stipulates the two predictors. Whether training learns this division of labor is open. For a sensitivity check, scale all the nonzero forward estimates by $1-\epsilon$. The relative variance becomes

$$
(0.99^{-16}-1)+\epsilon^2\,0.99^{-16}(2^{16}-1).
$$

At 1% scale error it rises to about 7.87. Measuring conditional accuracy at later masks matters even when the early proposal is strong.

### What it costs

The sum over candidate tokens in $\bar f(s)$ may require a separate sequence score for each child. On a large alphabet, apply the correction only to a small subset of candidates by setting the other child forecasts to zero in **both** terms. The subset must be fixed given the parent before seeing the next sampled token. This keeps the estimator unbiased. The same argument allows skipping whole depths. Another option is an independent unbiased estimate of the sibling average, which adds sampling noise.

The backward distribution alone cannot supply the correction for free. If we define $f(sa)=c(s)Q(a\mid s)/D(a\mid s)$ from that same proposal, then $W_i f(s_i)=W_{i-1}c(s_{i-1})$ and the correction vanishes identically. A separate masked forward query can provide genuinely different information even though its parameters are shared.

Compare variance times total cost per draw, including sibling evaluations. Fit any choice of correction strength on separate data. On the ARC benchmark keep the mandatory whole-trajectory filter before training tables and traces, and reserve exact marker rates for evaluation. This sampling calculation requires the actual law being estimated, including any conditioning. It cannot recover a positive rate for an event excluded under that law.

## Experiments in order

1. **Mask allocation.** Keep the model and per-mask CE fixed. Compare uniform gaps, a mixture with uniformly chosen scoring steps, and the same mixture with step probabilities proportional to hidden count. Track the forward and posterior chain losses separately, with matched compute and the original law lengths.
2. **Interaction.** Use the XOR and affine examples to compare separate additive logits, nonlinear late fusion and repeated message exchange. Report performance by whether the target row is recoverable. Then change the input law.
3. **Coherence.** On an enumerable law measure both local checks, input-law error, full-prompt error and true rate error. Include a deliberately wrong but internally coherent subject as a negative control.
4. **Evaluation.** Compare the four estimators in the copy example, then evaluate learned forecasts. Report hit rate, coverage, relative variance and cost. The procedure uses no extra training targets.

[Reproduce the finite calculations](check_bidirectional_math.py) with `python3 sequence_rates/notes/check_bidirectional_math.py`. The checks cover the hypothesis test, 1,728 combinations of affine subjects and masks, mask weights, the path identity, the success-probability bounds, and exact means and variances for all 256 binary events on three input bits under two proposals and three forward predictors.
