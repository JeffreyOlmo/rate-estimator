# Can a bidirectional model explain a language model in ARC's sense?

December 15, 2026 · [Checkpoint measurements](bidirectional_arc_audit.json) · [Qwen intervention measurements](bidirectional_arc_edits.json)

**My assessment is that the architecture supplies a useful representation of an explanation. It leaves two central problems open.** We need a way to derive or check the representation against the subject at affordable cost, and a way to keep it valid as the subject changes. Agreement among masked answers alone cannot do either job.

The reason to take the bet seriously is a specific identity. For a fixed event, multiply the model's forward rate by its reverse distribution over inputs. The result ought to equal the input law times the subject's probability of the event on each input. If those two measures agree, a single learned representation answers every supported reweighting of the input law. Their discrepancy controls how far these answers, and even a proposed gradient, can be wrong. Section 3 makes this quantitative.

The note develops three results for finite executions.

1. **Consistency.** Two ways of revealing a pair of tokens must give the same probabilities. Checking every such pair characterizes when all masked answers come from one joint distribution.
2. **Accuracy.** Comparing the predicted event-weighted input law with the subject's gives a common error bound for rates, input reweighting and directional gradients.
3. **Editing.** The conditional variation left at fixed inputs limits how much a change of parameters can move an event rate for a given Fisher cost.

The two retrospective measurements concern specific Qwen runs. The architecture here is the [bidirectional masking proposal](bidirectional_gap_training.md) and its [implementation](../../experiments/posteriorbench_gap/model.py). The [width-64 ARC sequence reference](../README.md) is a separate experiment.

## 1. The target ARC sets

The [presumption of independence paper, §4](https://arxiv.org/pdf/2211.06738#page=7) concerns reasoning about mathematical expressions given arguments. [Iterated estimation and error orthogonality, Definitions 2.1 and 2.4](https://arxiv.org/pdf/2410.01290#page=9) ask, roughly, whether further reasoning can predictably change the estimate and whether the reasoning can anticipate its own residuals. We can give those requirements an exact interpretation when arguments are revealed tokens. An arbitrary mathematical argument need not be a revealed token.

For a fixed architecture, subject parameters $\theta$, random question $c$, independent execution coins $u$, and scalar target $M_\theta(c,u)$, put $p_c=E_u M_\theta(c,u)$. At a budget of $b$ samples, the numerical part of [ARC's Matching Sampling Principle](https://www.alignment.org/blog/competing-with-sampling/) is

$$
E_c(\widehat p_{c,b}-p_c)^2\ \le\ b^{-1}E_c\,\operatorname{Var}_u M_\theta(c,u).
$$

The main formulation asks for one algorithm uniform in the weights, subject-specific advice of size $O(|\theta|)$ fixed before the question and budget, time $O(b\,\mathrm{Time}(M_\theta))$ and a mechanistic derivation. ARC leaves that last term informal. The train-and-explain variant also addresses the cost of obtaining the advice. [ARC's December account, §§3–4 and note 79](https://www.alignment.org/blog/ambitious-mechanistic-estimation/) calls for meaningful advice, updates through training, policy gradients, conditioning on deployment and ultimately a causal route to eliciting latent knowledge. It distinguishes stage 1's performance requirement from stage 2's stronger causal requirement. [The cumulative-error update](https://www.alignment.org/blog/on-cumulative-squared-error-for-mechanistic-estimators/) concerns a stronger conjecture.

Three consequences guide the analysis.

* A fixed score independent of $b$ can pass the numerical inequality for **every** $b$ only if it is exact almost surely. Let $b$ tend to infinity. An estimator that refines its answer with budget can escape this restriction.
* For one Bernoulli question, guessing zero already passes at $b\le(1-p)/p$ for $p>0$. For a trillionth-probability event, substantial relative accuracy is a much stronger demand over practical budgets. This distinction matters for [ARC's low-probability problem](https://arxiv.org/abs/2410.13211).
* A learned answer may be accurate for inductive reasons. An exact derivation from the weights or a checkable approximation has different evidential value.

## 2. Exactly when the masked answers obey ARC's two consistency principles

Fix the subject, input law and decoding policy. Write $S=(X,Y)$ for a finite execution, $P$ for its true law, $C$ for a partial assignment and $q_i(a\mid C)$ for the isolated model's normalized answer. The native tape stops before the first hidden token. This makes it a function of $C$ for a fixed subject. The same evidence must produce the same answer regardless of how it was revealed. The two directions below are queries of the **same** network. Neither direction is an individual stack.

At each reachable $C$ and pair of hidden positions define

$$
L_{ab}=q_i(a\mid C)q_j(b\mid C,i=a),\qquad
R_{ab}=q_j(b\mid C)q_i(a\mid C,j=b).
$$

**Theorem 1.** For the all-subsets mask family the following are equivalent, with identities required only on positive-probability evidence.

1. $L=R$ on every such square.
2. There is one joint law $Q$ giving all of the one-token answers. It is unique.
3. There is a normalized positive linear estimator $G_C$ on all functions of the execution, respecting known values and the model's one-token answers, with iterated estimation and error orthogonality. For nested revealed sets $U,V\subseteq W$ the two identities are

$$
G_U(G_W f)=G_U f,\qquad
G_V[(f-G_W f)G_U g]=0.
$$

Here $G_U$ maps a function to its estimate as a function of the values at $U$. In the second identity $U$ and $V$ need not be comparable. Respecting evidence means the estimator at an assignment only puts mass on completions of that assignment.

**Proof.** Multiply the factors in any reveal order. This normalizes by successive summation. Adjacent swaps preserve every atom by condition 1, including zero products. Every permutation is connected by swaps, so we can put any evidence first, followed by any desired target. Summing away the rest proves 2 and uniqueness. Given 2, conditional expectation under $Q$ supplies 3. For orthogonality, first condition on $W$ and take out the $W$-measurable factor $G_U g$. The remaining conditional residual is zero. Conversely, apply the tower identity in 3 to an indicator of $i=a,j=b$, first revealing $i$, then in a separate calculation first revealing $j$. Fidelity and linearity give $L_{ab}$ and $R_{ab}$ for the same quantity. This proves 1. The tower alone suffices for this implication.

This extends the [earlier gap calculation](bidirectional_math.md) to the full finite expectation operator. The adjacent-swap argument is also related to [Kim's work on order dependence](https://arxiv.org/abs/2605.09303). These are subjective identities under $Q$. They do not identify $P$.

**A distinction that matters in testing.** Checking only towers for single-token marginals misses dependence. Take two fair binary marginals. After seeing the first bit, predict that the second copies it. After seeing the second, predict that the first is its complement. Both averaged forecasts are fair. The two joint laws have disjoint support. Betting on the residual using the other bit detects the problem. In fact, for any proposed outer joint $J$ with the stated marginals, the conditional residual against a stake $1_{i=a}$ is $J_{ab}-L_{ab}$ in one direction and $J_{ab}-R_{ab}$ in the other. Their difference recovers the entire square discrepancy.

### Quantitative consequences for the training objective

For any two order laws $L,R$, any actual joint law $P$ and total variation $\mathrm{TV}=\tfrac12\|\cdot\|_1$,

$$
\max(\mathrm{TV}(P,L),\mathrm{TV}(P,R))\ge\tfrac12\mathrm{TV}(L,R).
$$

There is also an exact decomposition of the [random-order objective](random_order_masking.md). Let $\lambda$ be a distribution on reveal orders, $Q^\sigma$ their joint predictions, $A(s)=\exp E_\lambda\log Q^\sigma(s)$, $Z=\sum_s A(s)$ and $Q_*=A/Z$. With positive probabilities,

$$
\boxed{E_\lambda D_{\rm KL}(P\Vert Q^\sigma)
= D_{\rm KL}(P\Vert Q_*)-\log Z.}
$$

Expand both sides. The arithmetic-geometric mean inequality gives $Z\le1$, with equality exactly when the supported orders agree. The irreducible cost $-\log Z$ is the **minimum over every possible truth** of this average excess log loss. In particular, it does not need subject labels. For two equally likely orders it is $-\log\sum\sqrt{L_{ab}R_{ab}}$. Merging cells can only lower that floor by Cauchy–Schwarz.

For $N$ positions and the current uniform hidden count, uniform subset and mean hidden-token CE, the left side with uniform orders is $N\Delta$, where $\Delta$ is the isolated population excess loss per token. This follows by choosing a random step of a random permutation, as in [Uria, Murray and Larochelle](https://proceedings.mlr.press/v32/uria14.html). For the three-role average, a nonnegative regret bound for the mixture costs up to a factor of three when transferred to the isolated role. A two-order floor concerns that pair's loss. It is not the floor for the full training mixture.

**Transfer to the actual scoring order.** Suppose every adjacent swap changes the local pair law by at most $\delta$ TV at every reachable context. For any fixed complete scoring order $\tau$,

$$
\mathrm{TV}(P,Q^\tau)\ \le\ \sqrt{N\Delta/2}+\frac{N(N-1)}4\delta.
$$

One adjacent swap changes the complete law by the mean local TV over its common prefix because the conditional suffix is identical. Connect a uniform permutation to $\tau$ using the inversion count, whose mean is $N(N-1)/4$. Apply the triangle inequality, Pinsker and Jensen. If insertion of a fixed order can be justified locally, random masking need not pay the exponentially small probability of seeing that whole order. A few sampled squares do not establish the uniform premise. This is an additive guarantee.

### A failure measured without a ground-truth rate

I restored the three available single-prompt [sampled50 permutation checkpoints](../../experiments/posteriorbench_gap/SAMPLED50.md) for wc_0055 with their saved configurations. Write $Y_1,Y_2$ for response positions 3 and 4. For each pair of positions I kept its two top-64 marginal token sets, computed the $64\times64$ rectangle in both orders and pooled its complement into one cell. Hiding $X_1$ blocks all native reads throughout. No labels, peers or native states enter this diagnostic.

| Width, selected step | TV lower bound for $X_2,Y_1$ | TV lower bound for $Y_1,Y_2$ | Two-order KL floor for $Y_1,Y_2$ in nats |
|---|---:|---:|---:|
| 64, 2,048 | 0.075843 | 0.226686 | 0.087202 |
| 256, 1,920 | 0.000196 | 0.000169 | $1.55\times10^{-7}$ |
| 256, 2,304 | 0.001054 | 0.000464 | $1.36\times10^{-6}$ |

For width 64, the pair $(279,279)$ gets probability **0.014723** in chronological order and **0.094680** in reverse. For any possible truth, at least one of the two order laws is at TV distance at least **0.11334**. Even the simpler single-token tower fails. Contributions to the predicted second marginal from the top 64 first tokens alone exceed the direct second marginal by a total positive part of **0.16926**. Remaining first tokens can only add mass.

The smaller measured gaps at width 256 are lower bounds, not upper bounds. A context-insensitive product model passes all squares. The [prefix intervention study](../../experiments/posteriorbench_gap/CONDITIONING.md) and the first-token errors below illustrate the danger of optimizing for agreement alone. [Raw audit with checkpoint hashes](bidirectional_arc_audit.json)

## 3. How to connect the answers to the actual subject

If one complete input-first order gives the actual input law and the actual conditional decoder at every supported prefix, Theorem 1 propagates that joint to all orders. This anchor is indispensable. Any other decoder with internally consistent conditionals passes exactly the same identities.

Here is a quantitative replacement for an exact anchor. For a question $c$, write $h(x)=P(c\text{ occurs}\mid X=x)$ and $a(x)=D(x)h(x)$. Use the actual greedy indicator or the actual sampled likelihood as appropriate. Let $p=\sum a$, $f$ be the law-only score, and $B$ be the normalized reverse chain given the question. For a sequence-prefix question these readouts exist already. A general classifier requires a corresponding observable or integration over the event. Assume $B$ covers the support of $a$.

**Theorem 2.** One quantity measures the largest error in the event-weighted input law over tests with root mean square at most one under the reverse prediction.

$$
\begin{aligned}
\mathcal R
&=\sum_{B(x)>0}\frac{[a(x)-fB(x)]^2}{B(x)}\\
&=\sup_{E_B g^2\le1}\big(E_D[h g]-fE_B g\big)^2\\
&=(p-f)^2+p^2\chi^2(P(X\mid c)\Vert B).
\end{aligned}
$$

For $p=0$ the final term is defined as zero. To prove the middle line use Cauchy–Schwarz under $B$ with equality for a normalized copy of $a/B-f$ when nonzero. Split that random variable into its mean and centered part to get the last line. Thus the **best possible** reverse witness minimizes $\mathcal R$ at precisely the squared forward error. If $p>0$ it is uniquely the posterior. If $p=0$, $\mathcal R=f^2$ for any $B$.

This differs from requiring that the two stacks agree with one another. The actual decoder enters $a$. It also differs from drawing a completion after sampling $x$. Replacing $h$ by a binary rollout adds $\sum_x D(x)^2 h(x)(1-h(x))/B(x)$ to the second moment when covered. A miss on a tiny but important region can make the true residual enormous.

**What the same bound would buy.**

* **Matching sampling.** For Bernoulli questions it suffices to show $bE_c\mathcal R_c\le E_c p_c(1-p_c)$. Also, $(b+1)E_c\mathcal R_c\le E_c E[(1_c-f_c)^2]$ is sufficient because the right side is variance plus forward squared error. This latter sufficient test avoids a separately computed $p_c$ and is stronger for imperfect witnesses. Minimizing over unrestricted witnesses makes either test necessary and sufficient for the numerical condition. These statements do not bound verification cost.
* **Law shifts.** For $D'\ll D$ and $w=D'/D$, $p'=E_D[h w]$ is within $\sqrt{\mathcal R E_B w^2}$ of $f E_B w$. Extend $w$ explicitly, for example by zero, where $D=0$. If $B$ is supported on valid inputs of positive $D$ mass, exact answers for every point-mass restriction force $f B=a$ coordinate by coordinate. A posterior is therefore exactly the extra information needed for arbitrary supported shifts, up to the zero-rate case.
* **Rare events.** If $\sqrt{\mathcal R}\le\epsilon f$ with $f>0$ and $\epsilon<1$, then $p/f\in[1-\epsilon,1+\epsilon]$ and $\chi^2(P(X\mid c)\Vert B)\le\epsilon^2/(1-\epsilon)^2$. A low average CE gives neither premise.
* **Gradients.** For a fixed law, positive differentiable prefix likelihood and score $s(x)=\nabla_\theta\log h_\theta(x)$, $\nabla\log p=E_{P(X\mid c)}s$. For any edit direction $v$,

$$
\left|v^\top(\nabla\log p-E_B s)\right|
\le \frac{\sqrt{\mathcal R}}p\sqrt{\operatorname{Var}_B(v^\top s)}.
$$

Subtract the $B$-mean before applying Cauchy–Schwarz. This certifies the sign whenever the predicted directional effect exceeds the error bound in magnitude. It uses native gradients and treats $B$ as a distribution over valid inputs. It does not differentiate the learned estimate. A greedy winner is generally locally constant with jumps.

The identities apply equally to a coarsening such as $X_2$ alone if $a$ is marginalized to that coordinate. The resulting certificate concerns shifts and tests of that coordinate only. A gradient computed on complete prompts needs the full posterior or the corresponding conditional mean score.

### A way to verify the residual locally

Let $s$ be a revealed prompt prefix. Score the event with that prefix visible to get $f_s$, replacing the final $f_x$ by the actual $h(x)$. Define $Z_s=D(s)f_s/B(s)$ on the proposal tree, so $Z_\emptyset=f$ and $Z_X=a(X)/B(X)$. At each prefix before a reveal let

$$
d_s=E_{u\sim B(\cdot\mid s)} Z_{su}-Z_s,\qquad
v_s=\operatorname{Var}_{u\sim B(\cdot\mid s)} Z_{su}.
$$

Then, writing $S_i$ for the random prefix of length $i$ under $B$,

$$
\boxed{\sqrt{\mathcal R}
\le \sum_{i=0}^{n-1}\sqrt{E_B d_{S_i}^2}
+\sqrt{\sum_{i=0}^{n-1} E_B v_{S_i}}.}
$$

Telescope $Z_X-Z_\emptyset$. Split each increment into its conditional mean and a martingale difference. The latter are orthogonal, so their squared norms add. Apply the triangle inequality only to the predictable terms and their sum with the noise. With full prompt coverage, $d_s$ is the input-law tower error times $D(s)/B(s)$. The variance measures disagreement with the reverse allocation across siblings. When every $d_s=0$ the bound is exact. One can replace each local moment by a proved upper bound over a class of prefixes.

This describes a verification target for a compressed mechanism. Enumerating arbitrary prefixes is exponential. A bound based on selected examples alone cannot exclude a missed branch. The [importance and control-variate estimators](bidirectional_math.md) instead use samples to correct the answer.

### Measuring the sampling comparison

Take the finite law uniform over the 1,011 retained test records for wc_0055. Ask uniformly over all 248,320 IDs whether $Y_1$ equals that ID. A draw returns a binary answer. Only 96 IDs occur, but every requested ID enters the error. The sum of Bernoulli variances is 0.678366. Divide it by the sum of squared law-only errors to express accuracy in equivalent independent draws. For the residual, use $X_2$ alone and the exact joint histogram of $(X_2,Y_1)$, with $B$ a 90% raw reverse marginal and 10% empirical $X_2$ prior mixture. The mixture is an audit choice. The direct score is unchanged.

| Width, step | Forward TV | Sum of squared errors | Equivalent draws | Sum of posterior penalties $p^2\chi^2$ |
|---|---:|---:|---:|---:|
| 64, 2,048 | 0.5232 | 0.11785 | 5.76 | 1.471 |
| 256, 1,920 | 0.8316 | 0.30168 | 2.25 | 4.970 |
| 256, 2,304 | 0.8256 | 0.30218 | 2.24 | 4.930 |

The prior alone has penalty 0.4384. At width 64 the output evidence improves the mixed proposal over its blind version (1.645), yet the prior is substantially better. This particular witness fails even the one-draw sufficient test while the direct score beats one draw. This is a retrospective finite-law comparison, with no estimate of compute parity or population accuracy. It says nothing directly about the larger shared-prompt models or the ARC marker.

## 4. Exactly which rate changes can training produce?

The same conditional distributions also describe which changes a policy can make. A posterior tells us how much variation in the behavior comes from the input and how much remains under the model's control at that input. These two components determine the local cost of changing rates.

Let $J$ be a category of the sampled output, with $K_j(x)=P(J=j\mid x)$, $p=E_D K$, $B_j=P(X\mid J=j)$, and positive category masses. Consider any reward vector $r$. Write $C$ for the average within-input covariance of the category indicators.

$$
C=\operatorname{diag}(p)-E_D[KK^\top],\qquad
C_{jk}=p_j\left(1_{j=k}-E_{B_j}K_k\right).
$$

Thus an exact inverse and native conditional likelihoods determine the **entire** response matrix. In particular, for one event,

$$
\boxed{p(1-p)=p^2\chi^2(B_{\rm event}\Vert D)+E_D[h(1-h)].}
$$

Substitute $B_{\rm event}/D=h/p$. The first term is the variance left when one samples prompts but integrates the event exactly given each prompt. The second term is exactly the event's response to a unit increase in its log weight at every prompt, with each prompt renormalized separately. For a greedy subject the first term consumes all the variance. For a stochastic event equally likely at every input the second consumes all of it.

**Theorem 3.** For a smooth fixed-support policy at fixed $D$, let $s$ be its full conditional trajectory score, $F=E[ss^\top]$ its Fisher matrix, and $G=\partial p/\partial\theta$ the category Jacobian. Then

$$
GF^\dagger G^\top\ \preceq\ C\ \preceq\ \operatorname{diag}(p)-pp^\top.
$$

For each contrast $r$ the first quadratic form is the largest squared derivative of $r^\top p$ over parameter velocities of Fisher norm at most one. Equality with $r^\top C r$ holds exactly when the centered reward $r_J-r^\top K(X)$ lies in the span of the policy score coordinates, up to null events.

**Proof.** Conditional scores have mean zero given $X$. Hence $G=E[(e_J-K(X))s^\top]$, where $e_J$ is the one-hot indicator. The least-squares projection of the centered reward onto the score span has squared norm $r^\top GF^\dagger G^\top r$. This is also the squared maximum by Cauchy–Schwarz on that span. The original squared norm is $r^\top C r$. The second inequality subtracts $\operatorname{Cov}_D(K)$. This quantifies one obstacle to applying an output-rate gradient to a restricted parameter block.

### Finite changes and the cost of keeping inputs fixed

Suppose all $K_j(x)>0$ on the finite input support and the desired rate vector $t$ is in the simplex interior. Among all changed conditional output laws $H$ with $E_D H=t$, the unique minimum of $E_D D_{\rm KL}(H\Vert K)$ is

$$
K^\lambda_j(x)=\frac{K_j(x)e^{\lambda_j}}{Z_\lambda(x)},\qquad
Z_\lambda(x)=\sum_k K_k(x)e^{\lambda_k},\qquad
t_j=p_j e^{\lambda_j} E_{B_j}[1/Z_\lambda(X)].
$$

The last equation expresses all rate constraints through the old posteriors. The derivative of the rates at zero is precisely $C$. For a binary event the new rate is $p E_{B_{\rm event}}[e^\lambda/(1+(e^\lambda-1)h)]$. By Theorem 2, using $f,B$ in this last integral incurs absolute error at most $\max(1,e^\lambda)\sqrt{\mathcal R}$, uniformly over any specified bounded range of log tilts with the corresponding maximum factor.

**Proof.** Minimize $E_D\log Z_\lambda-t^\top\lambda$ modulo adding a common constant. The gradient is the rate mismatch and the Hessian the average tilted conditional covariance, strictly positive on nonconstant directions. With $\min_j\lambda_j=0$, the objective is at least $\min_j t_j\max_j\lambda_j+\log\min_{x,j} K_j(x)$, so a solution exists. Substitution gives the posterior formula. For any feasible $H$, the log ratio has two useful expansions.

$$
\begin{aligned}
E_D D_{\rm KL}(H\Vert K)
&=D_{\rm KL}(t\Vert p)+\sum_j t_j D_{\rm KL}(B_j^H\Vert B_j)\\
&=\underbrace{t^\top\lambda-E_D\log Z_\lambda}_{\text{minimum conditional cost}}
 + E_D D_{\rm KL}(H\Vert K^\lambda).
\end{aligned}
$$

The first line is the joint chain rule. In the second, the log ratio of the optimum to the old law is $\lambda_j-\log Z_\lambda(x)$, whose expectation is fixed by the constraints. This proves uniqueness and separates the unavoidable change in the input posteriors from excess cost. This is an application of [information projection](https://web.mit.edu/6.291/www/handouts/csiszar_Idiv.pdf).

The same minimum is attainable among arbitrary conditional **trajectory** laws by retaining the old within-category trajectories. For a prefix category it can be implemented by multiplying each native next-token probability by the ratio of expected final weight after and before that token. The factors telescope. For one exact prefix the only needed nontrivial probabilities are teacher-forced suffix probabilities along that prefix, since after a mismatch the continuation weight is one. For general classifiers these expectations can be hard. See also [controlled decoding](https://arxiv.org/abs/2310.17022) and [twisted sequential Monte Carlo](https://arxiv.org/abs/2404.17546). The minimum over arbitrary trajectory laws need not be attainable by a chosen weight matrix.

### Result on the archived Qwen edit

I integrated the [saved Qwen3.5-0.8B teacher-forced probabilities](../../experiments/qwen_rate_edit/README.md) over the fixed input law of 258,539 distinct prompt and opening-pair combinations, with multiplicities totaling 20,888,773. Inputs include the prompt and first two response tokens. Categories at response positions 3–4 are the three recorded two-token phrases, the rest starting with token 264, and everything else. I matched the **achieved** pooled rates after the edit. None of the constraints is per prompt.

| KL quantity | Nats per input |
|---|---:|
| Change in pooled category frequencies | 0.01126968 |
| Additional posterior change forced by fixing inputs | 0.00488919 |
| Minimum conditional cost for these rates | 0.01615887 |
| Saved edit's conditional cost on the five categories | 0.01638599 |
| Excess above the minimum | 0.00022711 |

The fixed-input minimum is **43.4% above** the marginal cost. The edit comes within **1.41% of the fixed-input minimum** on the measured categories. Relative to the last category, the optimal log weight for “ a structured” is **−0.193** even though its rate increased by 49.2%. The stronger suppression of “ a comprehensive” (−1.390) frees mass at overlapping inputs. The pooled rate change alone would give the wrong sign for the first log weight.

Across nonconstant reward contrasts the ratios of within-input to total variance range from **0.120 to 0.991** (generalized eigenvalues on the space modulo constants). Thus some contrasts are far easier to move than others even with unrestricted policies. The calculation uses the enumerated native rows, not a claim that the fitted mirror inferred these posteriors. The calculation does not measure changes within the five categories, general response quality or training cost. The archive uses a screened empirical input population and fresh conditional probabilities. It does not model the full edited distribution of input pairs or condition fresh outputs on reaching 50 tokens. [Computation and residual checks](bidirectional_arc_edits.json)

## 5. Observational masks and causal interventions

Even exact knowledge of every observational mask need not identify an intervention. With a fair latent bit $U$, compare $A=U,\ B=A$ with $B=U,\ A=B$. Both give equal fair observed bits, including every supported conditional, but forcing $A=1$ makes $B=1$ with probability one in the first and one half in the second. A known autoregressive generation order resolves some ambiguities for token interventions. It does not identify an unobserved world variable or the internal cause of a sensor reading. This is a limitation of observational evidence, not a disproof of ARC's proposal for logical causality.

## 6. The next result worth trying to prove

My priority would be a **budgeted verification theorem for the learned model on a specified transformer family**. Freeze the question distribution and disclose exactly which weights the estimator can see. Ask it to propose groups of prompt prefixes that share the same next-step calculation. For each group, verify from native weights bounds on the two local moments in §3, accounting for every omitted branch. Charge for creating, checking and updating the groups. Measure the resulting numerical sampling bound, the log-rate bound on deliberately withheld behaviors, and the score-projection gap in §4 separately.

That would turn the learned network into a proposer of a reusable argument whose conclusion can be checked independently of the examples that suggested it. For the trained models studied here we have evidence of both inconsistency and poor inverse coverage. Improving only the consistency score can reward ignoring evidence entirely.

## Reproduction

The [finite check](check_bidirectional_arc.py) uses exact fractions for every event on three bits and one stochastic event, each under two proposals. Run it from the repository root with Python alone.

```sh
python -m sequence_rates.notes.check_bidirectional_arc
```

The two read-only audits require the original run files, which are external to Git. The [checkpoint audit](audit_bidirectional_arc.py) reads the three trained `best.pt` snapshots and their parent banks under `artifacts/posteriorbench-gap-wc0055-v1/`. The [edit audit](audit_bidirectional_edits.py) reads the initial posterior-guided intervention's `result/result.json`, `result/logp.npz` and `panel/` counts under `artifacts/qwen-rate-edit-20261215/`. Its five-category KL uses a different objective from the [deterministic n-gram comparison](../../NGRAM.md).

```sh
python -m sequence_rates.notes.audit_bidirectional_arc
python -m sequence_rates.notes.audit_bidirectional_edits
```

The proofs are mathematical arguments accompanied by numerical and finite checks. They have not been verified in a proof assistant.
