# A lower-bound certificate for a cotrained rate estimator

Suppose the estimator predicts a 1% chance of an event. To certify that this prediction is at most twice the true rate, it suffices to prove that the event occurs with probability at least 0.5%. The main theorem below gives this **one-sided lower bound** for a fixed prompt and input law. It keeps the direction of the rollout’s errors and uses binary cross-entropy only for the final, subject-grounded step. The reverse guarantee, that the estimator does not underpredict by more than 2×, would require an upper bound on the true rate.

## What is being predicted?

Fix a training checkpoint, an observed prompt, a horizon $n$, and a target token $v$. Starting at the prompt, draw $n$ successive input tokens from a known law. After reading them, the subject selects its highest-scoring output token using a fixed tie rule. The **true rate** is the probability that this winner is $v$. The randomness comes from the uncertain inputs. A shared absorbing stop state can define the endpoint for sequences that end early.

Let $h$ denote the prefix observed so far, $u$ a possible next input, and $hu$ the prefix after appending it. The input law gives $u$ probability $\mu(u\mid h)$. Write $r_k(h)$ for the true rate with $k$ inputs remaining. Revealing the first input in the running example leaves 49 inputs to the **same** endpoint.

The estimator’s **full prediction** $F_k(h)$ comes from $k$ virtual steps. Its **early prediction** $E_k(h)$ reads the endpoint probability after the first pass. Thus $E_{50}$ predicts the winner at position 50. The first-pass next-token prediction would answer a different question.

The same notation covers a token occurring **anywhere** within the fixed horizon. For that event, a prefix that already contains the token has value one. A response that stops without a hit has value zero. Each child keeps the original endpoint. This is the event used in the worked example.

## Main theorem: a lower bound on the true rate

Fix the starting prompt $x$. Let $H_j$ be the random prefix after revealing $j$ actual input tokens, with $H_0=x$. All expectations use the current input law conditional on $x$. Let $q=F_n(x)$ be the full-rollout forecast for the event. At depth $j$, with $k=n-j\ge2$ inputs left, define the signed propagation discrepancy

$$
d_j=\mathbb E\!\left[F_k(H_j)-\sum_u\mu(u\mid H_j)F_{k-1}(H_ju)\right].
$$

A negative $d_j$ means that revealing a token increases the forecast on average. Either measure $d_j$ exactly, or certify an **upper** bound $d_j\le u_j$. The upper bound can itself be negative. For the last step, let $\varepsilon$ upper-bound the population excess binary cross-entropy against the subject:

$$
\mathbb E\,\operatorname{kl}\!\left(r_1(H_{n-1})\,\middle\|\,F_1(H_{n-1})\right)\le\varepsilon.
$$

Here $\operatorname{kl}(p\|m)=p\log(p/m)+(1-p)\log((1-p)/(1-m))$, with the usual boundary conventions. Define the lower endpoint of its sublevel set by

$$
\ell(m,\varepsilon)=\min\{p\in[0,m]:\operatorname{kl}(p\|m)\le\varepsilon\}.
$$

**Claim.** A certified lower bound on the true rate $r_n(x)$ is

$$
m_-=\max\!\left(0,\,q-\sum_{j=0}^{n-2}u_j\right),\qquad
L=\ell(m_-,\varepsilon),\qquad r_n(x)\ge L.
$$

For $n=1$ the sum is empty. To certify a deployed prediction $q_{\rm deploy}$ against 2× overprediction, check **$q_{\rm deploy}\le 2L$**. Use the prediction actually deployed, whether it is the full readout or the first-pass readout for the same event. The formula for $m_-$ uses the full readout $q$; when both readouts are available, their difference is known exactly.

**Proof.** Write $M_j=\mathbb E[F_{n-j}(H_j)]$. By conditioning on the next token, the mean of the child mixture at depth $j$ is $M_{j+1}$. Thus $d_j=M_j-M_{j+1}$, and summing gives

$$
M_{n-1}=q-\sum_{j=0}^{n-2}d_j\ \ge\ m_-.
$$

The law of total probability gives $\mathbb E[r_1(H_{n-1})]=r_n(x)$. Joint convexity of binary KL therefore gives $\operatorname{kl}(r_n(x)\|M_{n-1})\le\varepsilon$. If $r_n(x)\ge m_-$, the claim follows immediately. Otherwise $r_n(x)<m_-\le M_{n-1}$. For fixed $p$, $\operatorname{kl}(p\|m)$ increases with $m$ above $p$, so $\operatorname{kl}(r_n(x)\|m_-)\le\varepsilon$. By definition of the lower endpoint, $r_n(x)\ge L$. ∎

For $0<m_-<1$, the lower endpoint is zero if $\varepsilon\ge-\log(1-m_-)$. Otherwise solve $\operatorname{kl}(p\|m_-)=\varepsilon$ on $[0,m_-]$. A zero lower endpoint cannot certify a positive prediction against overprediction.

**Cotraining rule.** At initialization and each accepted checkpoint, establish the signed upper bounds and the base KL budget for that checkpoint’s subject, estimator, and input law. Accept the one-sided claim for each deployment query only if $q_{\rm deploy}\le2L$. Applying the theorem at each accepted update proves the claim throughout training. For estimates from finite audits, the upper bounds on both the signed discrepancies and the base KL must hold jointly over the queries and checkpoints claimed. Exact enumeration on a recorded outcome bank certifies that empirical law; covering new subject draws requires bounds under their law.

### Worked example with exact first-token weights

On the Tokyo Skytree prompt, the step-1,600 estimator forecasts a **55.75083%** probability of emitting the double-newline token in the next 50 reply tokens. Weighting all 49-step child forecasts by Qwen’s native first-token probabilities gives **72.22619%**. Their signed difference is the theorem’s first propagation term, $d_0=-0.1647535986$. The corresponding binary excess cross-entropy is **0.0576465244 nats**. Both calculations use all 248,320 token IDs and require no sampled continuations. An end-to-end certificate still needs the later propagation terms and the final one-step loss, or an independent bound on the weighted child error. [Worked calculation and verifier](examples/tokyo-skytree/README.md)

## Alternative two-sided certificates

The remaining results apply when both overprediction and underprediction must be bounded, or when only unsigned loss budgets are available.

We say $x$ is within **log budget** $b$ of $y$ if

$$
e^{-b}y \le x \le e^b y.
$$

A budget of $\log 2$ means within a factor of two. If $y=0$, the inequalities require $x=0$.

## Three conditions at one checkpoint

1. **One-step accuracy.** With one uncertain input left, $F_1(h)$ is within budget $b$ of $r_1(h)$. This anchors the estimator to the subject. One exact way to get the label is to evaluate the subject after each possible next input and add up the probabilities of inputs on which $v$ wins.
2. **Consistency of one soft step.** For each $k=2,\ldots,n$, the full prediction $F_k(h)$ is within budget $c_k$ of the weighted child prediction

   $$
   B_k(h)=\sum_u \mu(u\mid h)\,F_{k-1}(hu).
   $$

   A child sees one actual input and then forecasts the remaining steps. The parent takes a virtual step from a distribution over inputs. This condition bounds the difference those procedures make to the endpoint forecast.
3. **Early-exit accuracy.** $E_n(h)$ is within budget $a_n$ of $F_n(h)$ at the starting prefix. This compares readouts for the same event and costs one term regardless of the number of steps skipped.

For one starting prompt, the first two conditions must cover its positive-probability descendants at the corresponding remaining horizons. For a guarantee across all prompts and target tokens, use bounds that hold throughout that claimed domain.

## Two-sided pointwise theorem and proof

At any checkpoint satisfying the three conditions, the deployed prediction $E_n(h)$ is within log budget

$$
L_n=b+\sum_{k=2}^{n}c_k+a_n
$$

of the true rate $r_n(h)$. In particular, $L_n\le\log 2$ certifies a factor of two.

**What one prompt audit buys you.** At a fixed prompt, weighting every 49-step child forecast by the prompt’s next-input probabilities gives the exact child mixture. Comparing it with the parent’s 50-step forecast gives the exact propagation discrepancy there. The first and final readouts of the parent rollout also give its exact early-exit discrepancy. If the child forecasts already have certified error intervals, weighting their interval endpoints by those same probabilities gives a hard interval for the true parent rate. You can compare the deployed readout directly with that interval. Checking one-step accuracy along one realized continuation certifies the local predictions you checked; the parent rate also depends on the other continuations.

**Proof.** Set $C_1=b$. Condition 1 gives the claim for the full one-step prediction. Suppose every full child prediction with $k-1$ steps left is within budget $C_{k-1}$ of its true rate. Multiply each child’s lower and upper bounds by its input probability and sum. All the weights are nonnegative, so

$$
e^{-C_{k-1}}\sum_u\mu(u\mid h)r_{k-1}(hu)
\;\le\; B_k(h) \;\le\;
e^{C_{k-1}}\sum_u\mu(u\mid h)r_{k-1}(hu).
$$

Both sums of true rates equal $r_k(h)$ by the law of total probability. Condition 2 therefore places $F_k(h)$ within budget $C_{k-1}+c_k$ of $r_k(h)$. Induction gives $C_n=b+\sum_{k=2}^{n}c_k$. Applying condition 3 once gives the stated bound for $E_n(h)$. The argument uses inequalities and sums throughout, so it covers true zeros whenever the three conditions hold there. ∎

For example, budgets of $0.10$ for the one-step prediction, $0.01$ for each of 49 consistency comparisons, and $0.10$ for early exit sum to $0.69<\log 2$. These numbers illustrate the budget; they are not measurements of a checkpoint.

## Preserving the two-sided pointwise guarantee during cotraining

The proof above advances the **forecast horizon** at a fixed checkpoint. A second induction advances the **training checkpoint**.

1. **Initialization.** Choose an i.i.d. subject with tractable initial rates and initialize the estimator’s full and early predictions to those rates throughout the claimed domain. For example, an input-independent subject with a unique greedy winner has the same winner after every input. Its initial greedy-winner distribution is one-hot, even if its sampling softmax is broad. Exact initialization for that target requires the readout to represent zeros.
2. **Update.** Accept a proposed joint update only if a sound verifier reestablishes all three conditions at the new checkpoint with a total budget at most $\log 2$. Use the updated subject and its current input law. Direct endpoint checks, certified bounds carried forward from a previous checkpoint, or structural identities can establish individual conditions.
3. **Conclusion.** The initial checkpoint satisfies the theorem. Whenever a certified checkpoint takes an accepted update, the new checkpoint satisfies the theorem too. The guarantee holds after any number of accepted updates.

The error budgets add across virtual steps. They do not add across training time when each update preserves the same invariant. A bound on the *change* in discrepancy must account for any previous error. A small learning rate alone does not prevent a greedy winner from changing near a tie.

## How surprisal and cross-entropy can supply the one-step bound

At a fixed depth let $P(h)$ be the probability of reaching a real prefix $h$. Let $r_h$ and $q_h$ be the true and predicted one-step winner distributions there. Suppose there is a certified population **excess cross-entropy** bound in nats,

$$
\sum_h P(h)D_{\rm KL}(r_h\|q_h)\le\varepsilon.
$$

Excess CE is prediction CE minus the entropy of the true conditional distribution. Each KL term is nonnegative. Therefore every prefix with $P(h)\ge\alpha$ satisfies $D_{\rm KL}(r_h\|q_h)\le\varepsilon/\alpha$. A cumulative prefix surprisal bound $S$ gives $\alpha=e^{-S}$.

For one token with predicted probability $q$ and true probability $p$, pooling all other tokens into one outcome gives $\operatorname{kl}(p\|q)\le\varepsilon/\alpha$, where $\operatorname{kl}$ denotes binary KL. Invert that inequality in $p$ to get an interval for the true rate. If the whole interval lies inside $[e^{-b}q,e^b q]$, it certifies condition 1 for that token. To use this for a given root, cover every required one-step descendant or separately bound the contribution of any excluded mass. Small surprisal for each individual input can still leave a long prefix with tiny probability.

A held-out average estimates population CE. Turning it into a population guarantee requires controlling estimation error. Likewise, the CE difference between assisted and unassisted learned heads can be small when both are wrong. It supplies an accuracy bound only with a corresponding anchor to truth.

## From population losses to a bound for every rate

Suppose you want to certify the vector of predictions for one starting prompt, rather than check every possible continuation of that prompt. A precise average over continuations suffices. Rare branches contribute in proportion to their probability under the input law.

Fix a checkpoint, a starting prefix $x$, and horizon $n$. Write $H_j$ for the real prefix after $j$ input draws starting from $H_0=x$. All expectations below use the current input law conditional on $x$. Here $F_k$, $B_k$, $r_k$, and $E_k$ are **whole probability vectors** over the subject’s possible greedy winners at the same absolute endpoint. For a single phrase-occurrence event use two entries, hit and miss, with the same event history and stopping convention in the parent and children. Overlapping phrases do not form one categorical distribution.

### Which losses enter?

Write $D(P\|Q)=\sum_v P(v)\log[P(v)/Q(v)]$ for KL divergence, using natural logs. It equals cross-entropy against target $P$ minus the target’s entropy. At each checkpoint, suppose the following are certified **upper bounds**:

| Budget | Population quantity bounded | Target |
|---|---|---|
| $\varepsilon_{\rm base}$ | $\mathbb E\,D(r_1(H_{n-1})\|F_1(H_{n-1}))$ | The actual subject’s one-step winner distribution |
| $\varepsilon_j$, for $0\le j\le n-2$ | $\mathbb E\,D(B_{n-j}(H_j)\|F_{n-j}(H_j))$ | The mixture of child forecasts after revealing the next input |
| $\varepsilon_{\rm exit}$ | $D(F_n(x)\|E_n(x))$ | The full forecast at the original prompt and endpoint |

For $n=1$ the propagation sum is empty. Compute the exit term directly when you can read both vectors at $x$. Training may use cross-entropy because the entropy of a fixed target is constant in the prediction. For certification, use KL, or a sound upper bound on it. Ordinary nonnegative-label categorical CE is itself an upper bound on KL, often a loose one. A difference between assisted and unassisted CE is not automatically an upper bound on any row of the table. If the assisted prediction equals the child mixture by construction, its vector can supply the propagation target directly.

### Two-sided population interval at one checkpoint

Let $q_v=E_n(x)_v$ be the deployed prediction for token $v$. Define

$$
R=\sqrt{\varepsilon_{\rm exit}/2}
+\sum_{j=0}^{n-2}\sqrt{\varepsilon_j/2}
+\sqrt{\varepsilon_{\rm base}/2}.
$$

Then **simultaneously for every token** the true rate at $x$ satisfies

$$
r_n(x)_v\in I_v=[\max(0,q_v-R),\,\min(1,q_v+R)].
$$

For each token you may replace $\sqrt{\varepsilon_{\rm exit}/2}$ by the observed $|E_n(x)_v-F_n(x)_v|$. To certify a factor of two, check whether $I_v\subseteq[q_v/2,2q_v]$. For example, $q_v=0.010$ and $R=0.003$ certify $[0.007,0.013]$. The same radius at $q_v=0.0001$ leaves the factor unresolved. A certificate of exact zero requires a zero upper endpoint or a separate support argument. Obtaining a 2× certificate for **all** tokens requires passing the test for all of them.

**Proof.** Let $M_j=\mathbb E[F_{n-j}(H_j)]$. The components of these vectors all concern the same winner. The definition of the child mixture and iterated expectation give $\mathbb E[B_{n-j}(H_j)]=M_{j+1}$. Iterated expectation also gives $\mathbb E[r_1(H_{n-1})]=r_n(x)$. Thus the following vector identity is exact:

$$
\begin{aligned}
E_n(x)-r_n(x)
={}&E_n(x)-F_n(x)\\
&+\sum_{j=0}^{n-2}\mathbb E\!\left[F_{n-j}(H_j)-B_{n-j}(H_j)\right]\\
&+\mathbb E\!\left[F_1(H_{n-1})-r_1(H_{n-1})\right].
\end{aligned}
$$

The middle sum telescopes from $M_0$ to $M_{n-1}$. For any two categorical distributions $P,Q$, Pinsker’s inequality bounds the difference in probability of **any** event by $\sqrt{D(P\|Q)/2}$. Apply it to each term, take absolute values, and use $\mathbb E\sqrt{Z}\le\sqrt{\mathbb E Z}$ for nonnegative $Z$. This gives $R$. The same loss bounds work for all coordinates at once, so this deduction incurs no extra confidence penalty for the vocabulary size. ∎

If only a sum $L$ of the $n+1$ nonnegative KL terms in the table is bounded (counting each propagation depth separately), Cauchy–Schwarz gives $R\le\sqrt{(n+1)L/2}$. If the logger averages depths or uses different loss weights, restore those weights before using this formula.

### Which starting prefixes are covered?

A separate population bound conditional on each starting prompt yields the theorem for each such prompt. A single bound for a mixture of prompts also yields a pointwise result, but with a probability cost. If deployment starts at $x$ with probability $w_x>0$ and the mixture-average budget for a row is $\bar\varepsilon$, nonnegativity implies the conditional row is at most $\bar\varepsilon/w_x$. Substitute these inflated budgets in $R$ for that prompt. The same argument applies to prefixes at a specified depth under their actual distribution, with matched remaining horizon and endpoint. This gives intervals even for rare starting prefixes; their intervals may span $[0,1]$.

This distinction matters in deployment. To certify one common prompt, the theorem averages over all descendants of that prompt, including rare ones. To issue a prediction *from* a particular rare descendant, condition on reaching it. There is no guarantee for starts outside the supported input law from a distribution average alone.

### Measuring the budgets from the input law

Draw independent trajectories starting at $x$. A trajectory gives a correctly weighted real prefix at every depth, so there is no need to sample or enumerate prefixes uniformly. For a propagation term at a sampled prefix $h$, compute $F_k(h)$. If affordable, enumerate next inputs and evaluate $D(B_k(h)\|F_k(h))$ exactly there.

A cheaper option is to sample $m\ge1$ child tokens independently from the true $\mu(\cdot\mid h)$ and average their forecast vectors into $\widehat B$. Since $\mathbb E[\widehat B\mid h]=B_k(h)$ and KL is convex in its first argument,

$$
D(B_k(h)\|F_k(h))
\le \mathbb E[D(\widehat B\|F_k(h))\mid h].
$$

Thus the expected sampled loss upper-bounds the needed propagation loss. An individual draw need not upper-bound it. A one-child audit can be loose even with a perfect parent because the real input is informative. The same method applies to the base loss using one-hot votes from actual subject evaluations. More sampled children or winner votes tighten the approximation; enumerating all children with their true weights recovers the exact conditional target.

### A certificate through every training step

**Deterministic version.** Index candidate joint checkpoints by $t$. For each accepted checkpoint, certify the table’s population bounds for the current subject, estimator, and input law. Apply the theorem with those budgets to obtain $I_{t,x,n,v}$ for every stated prediction. If a factor of two is required throughout training for a specified set, accept only when all intervals for that set pass the inclusion test, or when another sound proof certifies the same inequalities. Exact i.i.d. initialization can establish checkpoint zero. Induction over accepted updates then gives the claim at every checkpoint. The radius at step $t$ uses that step’s losses alone. Bounding only the change in a loss requires carrying forward the uncertainty from the preceding step.

**Sampled version.** Here is one explicit simultaneous guarantee. Freeze each candidate checkpoint before its audit. For a given population budget, use $N$ fresh independent audit trajectories and an audit loss $Z$ with a known range $0\le Z\le M$. Exact KL or the sampled-mixture upper estimator above can be used. Hoeffding’s inequality gives the following upper budget with failure probability at most $\delta_i$:

$$
U_i=\min\!\left(M,\ \overline Z+M\sqrt{\frac{\log(1/\delta_i)}{2N}}\right).
$$

For example, if every scored forecast assigns each possible target outcome at least $\lambda>0$, then $M=\log(1/\lambda)$ suffices for categorical KL or CE. The floor must actually hold for the audited forecast. Clipping reported losses after observing them can hide large errors. Without a proven range, use another justified tail bound. Data reused across depths of a single frozen-checkpoint audit are compatible with a union bound; independent trajectories are needed for the displayed single-budget formula.

Assign risk across **all** sampled bounds used for acceptance, including rejected candidates and retries. For example, for proposal $t=1,2,\ldots$ with $J_t$ sampled bounds fixed before that audit, take $\delta_i=\delta/[t(t+1)J_t]$. The sum of the risks is at most $\delta$. Conditional on past training and audits, use fresh audit data for the new candidate. A union bound then gives probability at least $1-\delta$ that every upper budget is valid, and hence that every interval issued at every accepted checkpoint covers its true rate. Choosing a checkpoint after repeatedly examining the same validation data needs a separate justification. If each phrase is scored as a separate binary event, include each sampled phrase-specific budget in the risk allocation.

This proves a deterministic statement given hard population bounds and a confidence statement given finite audit samples. Access to the input law makes the sampling design possible. It does not establish numerical loss budgets for a trained checkpoint.

## What remains to verify for the current estimator

The soft rollout feeds a predicted vocabulary vector through a nonlinear update. Computing a forecast from that vector can give a different result from computing the child forecasts separately and averaging them. For the pointwise theorem, Condition 2 requires a uniform propagation bound. For the population theorem, the child-mixture loss provides the propagation quantity directly, and a certified upper bound on its expectation suffices. A structural bound from the weights, activations, or update rule could eliminate explicit branch audits. The current training losses and an exact i.i.d. start do not establish that bound. The theorem also does not show that a verifier will accept useful-sized updates.

For a phrase-occurrence target, the same proof works if the child remembers whether the phrase has already appeared, any partial match needed to complete it, and the original endpoint. Early and full readouts must both predict that occurrence event. For a positional winner target, both must instead predict the winner at the specified position.
