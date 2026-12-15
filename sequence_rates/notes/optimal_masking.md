# Choosing masks for bidirectional rate estimation

The [two-gap architecture](bidirectional_gap_training.md) can predict many tokens per pass. The choice of mask specifies which facts the estimator sees. The weight on each hidden position specifies which questions it is paid to answer. These two choices have substantially different effects.

## Recommendation

Start with a simple distribution over **prediction tasks**, sampled before drawing the matched trajectory. With $n$ prompt positions and $m$ output positions, use the following three components.

| Share | Evidence | Target for that component |
|---:|---|---|
| 50% | Draw $j$ uniformly from $0,\ldots,m-1$. Hide all inputs and show the first $j$ outputs. | The next output $Y_{j+1}$ |
| 25% | Draw $r$ uniformly from $1,\ldots,m$ and $i$ from $0,\ldots,n-1$. Show the first $i$ inputs and first $r$ outputs. | The next input $X_{i+1}$ |
| 25% | Draw the two gaps uniformly from all legal mask pairs. | Mean CE over all hidden positions |

For the third component, include interior gaps that expose evidence on both sides. A subject can reveal a useful rule through an ordinary reconstruction problem that neither of the first two chains encounters. See the [shared-predicate example](bidirectional_math.md#1-what-masked-reconstruction-can-teach-beyond-the-rate).

These are **loss shares**. In the recommended implementation, combine all components that can produce the sampled mask. Give every hidden position positive weight using the formula in §1. The resulting loss is still count-weighted conditional vocabulary cross-entropy. It changes the proposal's equal averaging over hidden positions. For the version that keeps that averaging exactly, use §3.

I chose a 50% floor on direct forward supervision because the reference is evaluated on isolated sequence NLL. I gave backward inference and general reconstruction equal standing in the remaining budget. This is a starting preference. The exact optimization below works with other priorities. For $32+32$ positions the simple mixture is within 0.008% of the optimal worst-case coverage of the other two tasks under that floor.

## 1. Optimize the questions first

Let $z=(G,t)$ denote a legal mask and one hidden target. Let $d_z$ be its expected conditional KL error on matched occurrences. A training scheme with mask probability $\pi_G$ and unit-sum within-mask weights $w_{t|G}$ has excess population loss

$$
R=\sum_z b_z d_z,\qquad b_{Gt}=\pi_G w_{t|G}.
$$

All comparisons of excess loss subtract the Bayes optimum of the corresponding objective. Raw CE also includes irreducible entropy.

Write $G_{ij}$ for the mask showing exactly $X_{1:i}$ and $Y_{1:j}$. It hides $g_{ij}=n+m-i-j$ tokens. Define three distributions over prediction tasks. All unspecified entries are zero.

$$
\begin{aligned}
F(G_{0j},Y_{j+1})&=f_j,\\
B(G_{ir},X_{i+1})&=u_r/n,\\
A(G,t)&=1/(N|G|)\quad(t\in G).
\end{aligned}
$$

$N$ counts legal mask pairs. $F$ measures forward scoring, $B$ measures posterior prediction, and $A$ measures general reconstruction. Use $f_j=1/m$ for the reference horizon's mean per-token NLL. Use $u_r=1/m$ for equal weight across possible event prefix lengths. By the KL chain rule,

$$
J_F=\sum_z F_zd_z=\frac1m D_{\rm KL}(P_Y\|q_F),\qquad
J_B=\sum_z B_zd_z=
\sum_{r=1}^m\frac{u_r}{n}\,\mathbb E_{Y_{1:r}}D_{\rm KL}(P_{X\mid Y_{1:r}}\|q_B^{(r)}).
$$

The displayed forward equality uses uniform $f$. For a first-token event, its posterior conditions on $Y_1$ with the rest hidden. Training only on the fully exposed continuation teaches a different posterior. If only $r=1$ matters, put all of $u$ there. If scoring reports the mean of per-token NLLs at horizons drawn from a distribution $v$, use $f_j=\sum_{r>j} v_r/r$. For horizons $1,2,4,8,16,32$ equally weighted, the first forward step gets 63 times the weight of the last. For a single 32-token NLL they get equal weight.

### Turn any target distribution into one pass per mask

For the simple mixture let $b=0.5F+0.25B+0.25A$. In general,

$$
\boxed{\pi_G=\sum_{t\in G} b_{Gt},\qquad
w_{t|G}=\frac{b_{Gt}}{\pi_G}.}
$$

Draw $G$ and use $\sum_t w_{t|G}\,\mathrm{CE}_t$. This is the exact conditional expectation of drawing one component and scoring its target, conditional on the mask and execution. The expectation of the gradient is preserved and its covariance cannot increase, by total covariance. This assumes shared predictions at the same mask and no component identity fed to the network.

For example $G_{0,1}$ hides the whole prompt and shows one output. It trains $Y_2$ for the forward chain and $X_1$ for the inverse chain. In the $32+32$ simple mixture these two terms have relative weights $64:1$ before adding the small uniform component. Normalizing within the mask alone would miss how often the two questions arise in the workload.

For one fixed target $a$, choosing $b=a$ makes $R=J_a$ exactly. No coefficient-wise worst-case guarantee can improve on this. The distinction between masks and the conditional queries they induce is also central to [Shih, Sadigh and Ermon's any-order modeling work](https://arxiv.org/abs/2205.13554).

## 2. The exact optimum for protecting several tasks

For any target distribution $a$, define its guaranteed coverage under $b$ as

$$
c_a(b)=\min_{z:a_z>0}\frac{b_z}{a_z}.
$$

This is the largest $c$ satisfying $R\ge c J_a$ for every nonnegative error table. Sufficiency follows term by term. Necessity follows by placing all error on a least-covered question. This is a sharp guarantee when we make no assumption about transfer between predictions. Parameter sharing can make such isolated errors unrealizable.

**Design criterion.** Guarantee at least $\alpha$ of the best possible forward coverage. Maximize the smaller of the backward and general coverages. With free within-mask weights and $0\leq\alpha<1$, the solution is

$$
\boxed{b_z^*=\max\{\alpha F_z,\ \gamma B_z,\ \gamma A_z\},\qquad
\sum_z b_z^*=1.}
$$

**Proof.** For a proposed $\gamma$ each coordinate must meet three lower bounds. The smallest feasible mass is their maximum. If the sum exceeds one, no sampler works. Otherwise distribute the remainder arbitrarily. Increasing $\gamma$ until the sum reaches one attains the optimum. The scalar equation is monotone and simple to solve by bisection. The same argument works with any finite set of tasks, including special event lengths and separate masks used for conditional forward corrections.

### Why the answer is close to a simple mixture

The two deployed tasks never ask for the same token at the same mask, even when they use the same mask. The general task does include both. For $n=m=32$ and uniform priorities, $A$ assigns a total mass of $0.00015920069$ to their union. With $\alpha=1/2$, the forward and backward terms dominate the general floor on those coordinates, giving

$$
\gamma=\frac{0.5}{2-0.00015920069}=0.2500199017.
$$

The simple mixture guarantees $\gamma\geq0.25$. Relative to the optimum, its possible loss in coverage is less than $0.008\%$. The robust solution preserves roughly half the forward budget, a quarter for backward queries and a quarter for every other question together.

If there is no preference for forward scoring, maximize the minimum over all three qualities by normalizing $\max(F_z,B_z,A_z)$. This gives approximately one third to each. If only forward quality matters and no transfer can be assumed, $b=F$ is optimal for this criterion. No proof of coverage can determine the value of an auxiliary task to the actual shared network.

## 3. Exact optimum with the original mean over all hidden tokens

Here $w_{t|G}=1/|G|$ is compulsory. A target $a$ has best possible dedicated coverage $1/Z_a$, achieved by

$$
Z_a=\sum_G |G|\max_{t\in G}a_{Gt},\qquad
p_a(G)=\frac{|G|\max_{t\in G}a_{Gt}}{Z_a}.
$$

Indeed $R\ge cJ_a$ requires $\pi_G\ge c|G|\max_t a_{Gt}$ for every mask. Summing proves the upper bound. This recovers the earlier proportional-to-gap-size rule when the target is a single uniformly weighted chain.

For uniform forward steps and uniform posterior lengths,

$$
Z_F=n+\frac{m+1}{2},\qquad
Z_B=\frac{n+m}{2},\qquad Z_A=1.
$$

The practical implication is that an otherwise perfect choice of masks cannot make the next output get more than $1/48.5$ of the total loss **while giving every forward step equal direct weight** in the $32+32$ example. With a single joint path that reveals all outputs and then all inputs, the earlier rule uses 74.62% of draws on forward masks and 25.38% on backward masks. That calculation only covers the posterior given the entire output.

For multiple workloads protect a fraction of **each workload's own dedicated optimum**. The exact answer is

$$
\boxed{\pi_G^*=\max\{\alpha p_F(G),\ \gamma p_B(G),\ \gamma/N\},\qquad
\sum_G\pi_G^*=1.}
$$

The proof repeats §2 on mask probabilities. Taking the maximum gives credit for predicting several useful positions in a single pass. A sum would double-count some of the protection already provided by other draws.

### Numerical comparison

For $n=m=32$, $\alpha=0.5$ and uniform step and posterior priorities, there are 32 forward masks, 1,024 inverse masks and 31 shared masks. The union contains only 1,025 of 279,840 gaps.

| Quantity | Equal weight on every hidden token | Adjustable token weights |
|---|---:|---:|
| Forward masks, including overlap | 50.000% | 50.760% |
| Backward masks outside the forward set | 24.465% | 24.330% |
| Other masks | 25.535% | 24.910% |
| Total loss on actual forward factors | 1.031% | 50.000% |
| Total loss on actual inverse factors | 1.775% | 25.002% |
| Worst protected fraction of dedicated backward and general coverage | 25.629% | 25.002% |

The first three rows count draws. The next two sum CE coefficients. The last row has a different denominator in each column. With equal token weights, shared masks overexpose the first input relative to later inputs, so total backward loss mass can exceed the minimum protection. The change in coefficients does not predict an equal change in gradient norm, sample efficiency or accuracy.

Using the equal-token version directly is simple. On forward masks sample $j$ proportional to $n+m-j$. Among the remaining inverse masks sample $(i,r)$ proportional to $n+m-i-r$. Draw the remaining gap pairs uniformly. The first three numbers in the left column set the mixture for these dimensions. Recompute per length using the formula when sizes or priorities change.

## 4. The optimal mask for one rare rate can be very different

Take a deliberately simple learner that fits a separate conditional frequency table for each mask and token, with no transfer. One independent execution is assigned to one mask. Each mask can have many targets. Scaling all observations of one table by a constant leaves its empirical conditional frequencies unchanged. Hence diluted loss weights do not by themselves imply poor statistical efficiency.

For one string $y$ let $p_j=P(Y_{j+1}=y_{j+1}\mid Y_{1:j}=y_{1:j})$ and $r_j=P(Y_{1:j}=y_{1:j})$, starting with $r_0=1$. Assign $N_j$ independent draws to the forward mask at depth $j$. Only about $N_j r_j$ will reach that prefix. When expected counts are large and $0<p_j<1$, the delta method gives

$$
\operatorname{Var}(\log\widehat p(y))\ \simeq\
\sum_j\frac{1-p_j}{N_j r_jp_j}.
$$

Given per-draw cost $c_j$ and total budget $\sum_j c_jN_j$, Cauchy–Schwarz gives the asymptotically optimal allocation

$$
\boxed{N_j\ \propto\ \sqrt{\frac{1-p_j}{c_j r_j p_j}}.}
$$

For constant $p_j=0.1$ and equal costs, each additional step warrants $\sqrt{10}$ times as many draws. This describes a table estimator with independent batches. It is an oracle comparison. The formula depends on the unknown rates and loses validity when positive counts are scarce. A fixed budget and mask changes alone cannot supply positive examples of a held-out mechanism.

**Finite check.** Let $n=m=2$, use independent output bits with success probability $0.1$, and estimate the probability of $11$. Split 1,000 executions between the two forward masks. Use $(H+1/2)/(C+1)$ for each conditional estimate with $C$ matching visits and $H$ hits, so log errors stay finite. At depth zero $C$ is the allocated count. At depth one $C$ is binomial with success probability 0.1. Given $C$, $H$ is binomial with the same probability. Summing these probabilities and searching every nonempty split gives the following results.

| Allocation principle | Draws on the second mask | Expected squared log-rate error |
|---|---:|---:|
| Forward-only coverage with mean hidden-token CE | 429 | 0.25988 |
| Equal forward depths | 500 | 0.22535 |
| Large-sample variance formula | 760 | 0.16809 |
| Minimum over all 999 splits | 773 | 0.16791 |

The coverage solution allocates more draws to the first mask because it hides four tokens versus three. The rare-rate solution allocates more to the second because only one execution in ten reaches the relevant prefix. The two optimizations answer different questions even on a two-token task.

### The opposite extreme with transfer

In the [shared-predicate example](bidirectional_math.md#an-exponential-advantage-from-one-ordinary-backward-question), a rate $p=\theta^d$ and a common reconstruction with probability $\theta$ share a single parameter. The Fisher information about $\theta$ per binary label is

$$
I_{\rm rare}=\frac{d^2\theta^{d-2}}{1-\theta^d},\qquad
I_{\rm common}=\frac1{\theta(1-\theta)}.
$$

This follows by differentiating the Bernoulli log likelihood. At $d=12,\theta=0.1$ the ordinary reconstruction carries about $7.72\times10^8$ times as much information per label as the rare indicator. Here the best of those two equal-cost label choices is the auxiliary question, provided the learner knows the shared relationship. The comparison counts one label at a time. Multiple labels from one execution can be correlated. The key unknown in the real transformer is how effectively it transfers such information.

## 5. How to adapt after the first run

Keep two decisions separate.

**Changing what the model learns.** Within the general component, compare broad mask families. Include partial prompt prefixes with output suffixes hidden, interior prompt gaps, interior output gaps, and both interiors. Compare each against spending the same compute on the direct tasks. From a common optimizer checkpoint run short matched branches and evaluate the decrease in the chosen deployment loss per unit of compute on an independent tuning subset of the training data. Use several starting checkpoints because what transfers may change during training. Never select masks using the final evaluation split or exact marker rates.

For small updates $\theta\mapsto\theta-\eta u_G$, the predicted improvement in deployment loss $J$ is $\eta\nabla J^\top u_G+O(\eta^2)$. Measure it with a fresh probe batch. With Adam use the actual preconditioned update. A large reconstruction loss alone can mean irreducible uncertainty. This local test is related to [Du et al. on auxiliary gradient similarity](https://arxiv.org/abs/1812.02224). A longer branch can detect transfer missed by a single-step test.

**Changing how efficiently a fixed objective is estimated.** Let $\pi_G$ and $w_{t|G}$ specify the objective and let $g_G$ be a random gradient of the within-mask loss. Sample a mask from $q$ and multiply the whole within-mask loss by $\pi_G/q_G$. For equal-cost independent draws, minimizing the trace of gradient covariance is equivalent to minimizing $\sum_G\pi_G^2\mathbb E\|g_G\|^2/q_G$. Thus

$$
q_G^*\propto\pi_G\sqrt{\mathbb E\|g_G\|^2}.
$$

This is the mask-level version of [gradient importance sampling](https://proceedings.mlr.press/v80/katharopoulos18a.html). Estimate second moments from prior batches by mask family. Mix in a fixed amount of the original schedule to bound importance weights. If samples have different costs and counts can be fixed per stratum, the corresponding independent stratified allocation is $N_G\propto \pi_G\sqrt{\operatorname{tr}\operatorname{Cov}(g_G)/c_G}$. This follows by minimizing $\sum_G\pi_G^2\operatorname{tr}\operatorname{Cov}(g_G)/N_G$ under the cost constraint. The unbiasedness claim is about the gradient before clipping and optimizer transformations.

There is no importance correction when deliberately changing the loss shares. Applying the correction back to a uniform-gap objective would undo the intended reweighting.

## 6. Practical comparison

1. Keep the proposed two stacks and compare the following at matched compute. Start with forward-only next-output CE, uniform two-gap mean CE, the schedule in §3 and the schedule in §2. To isolate the effect of broad reconstruction, also test the weighted forward and backward tasks without general masks. To isolate token weighting, use exactly the same masks as in §2 and average hidden CE uniformly.
2. Report isolated forward per-token CE by depth, posterior CE by event length and input position, and rare-event log error on separate positive controls. Also measure posterior hit rate and importance-weight variance where replay is allowed. A lower average masked loss across different mask distributions is uninterpretable on its own.
3. Vary the forward floor and the allocation across posterior lengths only on the tuning data. If forward NLL is the main objective, keep the simplest variant whose held-out gains replicate. The analytical coverage criterion supplies the baseline. It cannot identify the best trained-network mixture in advance.

For the ARC procedure keep the eight original lengths and equal law weights, the three receiver roles, occurrence-weighted conditional vocabulary CE, and isolated law-only scoring. Build a schedule per law using its maskable length, leaving any permanently visible BOS fixed. Apply the whole-trajectory adjacent-pair filter to every split before tables or traces. Use mask randomness independent of the current execution, and expose only native states computed without hidden tokens. The guarantees refer to the isolated receiver. An average across three roles scales its direct coefficient by its role weight. Keep exact marker rates for evaluation only.

### Reproduce the calculations

The [reference sampler](mask_design.py) implements the optima from §§2–3. Run it from the project root with Python 3. It also computes the finite two-bit example by binomial summation.

~~~python
from random import Random
from sequence_rates.notes.mask_design import Schedule

rng = Random(7)
schedule = Schedule(n=32, m=32, floor=0.5, weighted=True)
(input_gap, output_gap), ce_weights = schedule.draw(rng)
~~~

Intervals are zero-based and half-open in their own segment. The empty interval is at the segment end. CE weights use indices in the concatenated sequence of maskable inputs followed by outputs. If BOS is permanently visible, map the indices back with the appropriate offset. The sampler stores the targeted masks explicitly and draws ordinary gaps by rejection. It reads no trajectories and changes no trainer.
