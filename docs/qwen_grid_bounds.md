# Finite supervision and the full Qwen history

*Research note · 16 December 2026 · [Typeset PDF](qwen-grid-bounds.pdf) · [Checked constants](../results/qwen-bounds.txt) · [Reproduce the constants](../research/qwen_grid_bounds.py)*

## 1. Which predictions can the data certify?

**A small change from initialization is built into the saved predictor.** For every five-token string scored by the forward procedure, the fitted history arm must stay within a factor of 1.47 of the initial subject. This follows from the trained readout alone, even if the preceding attention stack supplies adversarial states. It does not establish factor-two accuracy against the final subject.

**The subject itself has limited selectivity.** Its frozen vocabulary frame and recorded updates force every stochastic next-token probability into a narrow absolute interval. Any single token can change by a factor below 93 between any two contexts. Even a global search for the best possible context cannot drive one token to probability 0.1 in this run.

**The difficult quantity is one projected error.** For a five-token query the log-rate error differs from a signed sum of five selected logit errors by less than 0.040 nats. It suffices to control that sum within 0.65 nats. Directional errors may cancel. There is no need to recover the entire hidden trajectory accurately.

**Finite masked supervision alone cannot certify the learned answer to an unseen query.** I give a sharp conditional recovery theorem on page 8. It specifies exactly what the history would have to reveal under a linear representation assumption. The theorem permits nonlinear features and works with a single subject.

### Two distinct questions

Let $x$ be a context following the fixed start and let $y$ be a specified continuation of length $m$. Write $u_i=(\mathrm{start},x,y_{<i})$. Define

$$
s(x)=\prod_{i=1}^m p_T(y_i\mid u_i),\qquad
R(y)=\mathbb E_{x\sim\mu}s(x).
$$

The dashboard scores a complete five-token path from the fixed start. For an unknown context, the target is the second expression. To stay inside the five-position task take $|x|+m\le5$. The source of contexts must be specified. The results concern positive stochastic probabilities, with the native path exclusions respected. They do not concern deterministic greedy winners.

Pages 2–5 treat information and worst cases. Pages 6–7 treat unknown contexts. Pages 8–10 give a finite-data theorem, including the joint bound across contexts. Page 11 gives the checks and assumptions.

## 2. What full history and unlimited capacity mean

The [run configuration](../results/ortho-config.json) fixes 128 clipped SGD updates, 32 scored training positions per update, 129 rows and 512 estimator updates. Both directional streams share a four-layer, width-192 stack. The head has $V=248320$ rows and $d=1024$ columns. The vocabulary gain is one. The random body has a nonzero initial readout, so the initial law need not be exactly uniform.

Each training window supplies its tokens, projections of initial and pre-update activations, full pre- and post-update final hidden states, logit sketches and step size. These are 4,096 training positions. Different updates generally use different windows. The query supplies visible tokens and initial features of its compacted input span. The grid never gets the terminal state of an unseen query. The writable history can carry information between rows, so the other rows belong to the estimator input as well.

### Three separate guarantees

**Deterministic replay.** If the exact initial model or reproducible seed, ordered data, optimizer, clipping, numerical conventions and all relevant randomness are known, then induction determines every subject weight. With unrestricted computation, exact forward evaluation gives zero error on specified strings. A finite context law can in principle be summed exactly. This is an information statement about the experiment, not an implementation by the grid.

**Unlimited fitting capacity.** Keep all the input restrictions and allow an arbitrary map from the observable grid to the correction. For a visible input key absent from training, a second map can agree at every training key and change its correction there by $\lambda(c_j-c_y)$, where $c_v$ are centered vocabulary rows and $c_j\ne c_y$. The log odds of $y$ against $j$ decrease by $\lambda\|c_j-c_y\|^2$. As $\lambda\to\infty$, the absolute log error is unbounded. This holds even if the empirical minimum is positive. It changes only the predictor. The true subject stays fixed.

**Fixed output architecture.** An unlimited computation inside the stack still passes through a final LayerNorm and affine map. With that readout fixed, arbitrary internal computation is bounded. Pages 4–5 analyze the actual saved map. Unlimited capacity is an idealization, and does not turn a fixed width-192 readout into a free 1,024-dimensional vector.

The same history repeats across all training grids. An arbitrary learner can memorize it. The step-only arm also has access to times and masked tokens. A mechanism that transfers information between different inputs is an additional assumption. In particular, scaling the capacity of the attention stack cannot make the saved final projection span more directions.

## 3. What one dense label identifies

Let $W$ be the actual stored frame. Define $P=I-\mathbf1\mathbf1^\top/V$, $C=PW$, rows $c_v^\top$, and $G=C^\top C$. Define

$$
A(h)=\log\left(V^{-1}\sum_v e^{c_v^\top h}\right),\qquad
\ell_v(h)=-\log V+c_v^\top h-A(h).
$$

Centering leaves the softmax unchanged. $G$ is positive definite by the stored Gram and column-sum checks. No exact floating-point orthogonality assumption is needed.

The training label for a complete underlying prefix $u$ is $\Delta\ell=\ell(h_t(u))-\ell(h_0(u))$, shifted by the anchor log probabilities when the loss is formed. A single dense change label determines

$$
h_t(u)-h_0(u)=G^{-1}C^\top\Delta\ell.
$$

For two states $a,b$ and $e=\ell(a)-\ell(b)$,

$$
V^{-1}\|e\|^2=V^{-1}\|C(a-b)\|^2+[A(a)-A(b)]^2.
$$

Projecting a coordinate vector onto the span of $C$ and $\mathbf1$ gives the sharp linear-subspace inequality

$$
|e_v|\le\sqrt{1+V c_v^\top G^{-1}c_v}\ \mathrm{RMS}(e)
\le35.21\,\mathrm{RMS}(e).
$$

This also holds for a difference of two log-probability changes. An upper bound of 0.0039 on the dense RMS at each of five **actual forward evaluations** suffices for factor two. The dashboard training average supplies no such per-query bound.

### Masked labels and complete prefixes

For an interior gap the anchor is computed on the compressed visible span. The loss fits a change on the underlying complete prefix. Squared loss targets a conditional mean of changes, projected into the feasible readout family. It does not score a normalized posterior over missing contexts. With a nonuniform initial model even a single masked target plus its anchor need not itself be a normalized log distribution.

More precisely, group positions by their observable inputs and anchor. With weights $w_i$ normalized within a group and labels $b_i$, the group loss is $\sum_i w_i\|b_i-\bar b\|^2+\|f-\bar b\|^2$, where $\bar b=\sum_iw_ib_i$. The first term is irreducible for that information. A unique key has zero first term even if an unlimited learner is merely memorizing it.

Replaying the saved mask seed gives 439 last-token labels at the terminal checkpoint. Only 30 have every causal input visible and four use exactly the evaluation row's mask. The other grid rows may still differ. Dense supervision gives vocabulary coverage at an observed position, with no automatic coverage of a new prefix.

## 4. How history bounds the subject on every context

The [pinned Qwen normalization](https://github.com/huggingface/transformers/blob/v5.13.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L673-L686) gives $h=\gamma\odot r$ with $\|r\|\le32$. The effective gain [starts at one](https://github.com/huggingface/transformers/blob/v5.13.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L759-L766) and is trained. A general clipping bound gives $\|\gamma_T-\mathbf1\|\le0.64$. The pre-update history gives a much tighter coordinate bound.

Write $h_b$ for a pre-update final state, $v_b$ for its target and $p_b$ for its softmax. For a clip multiplier $\alpha_t\in[0,1]$, step size $\eta=0.005$ and block size 32, the chain rule gives

$$
\gamma_{t,j}-\gamma_{t-1,j}
=\frac{\eta\alpha_t}{\gamma_{t-1,j}}
\operatorname{avg}_b h_{b,j}\left(c_{v_b,j}-(C^\top p_b)_j\right).
$$

Put $K\ge\|C\|_{\rm op}^2$, $\rho=\max_v\|c_v\|$, $H_t=\max_b\|h_b\|$, $B_t=\rho H_t$. Since $C^\top\mathbf1=0$ and the mean exponential is at least one,

$$
\|C^\top p_b\|\le J_t=\frac{K H_t}{V}\frac{e^{B_t}-1}{B_t}.
$$

This follows by subtracting one from each exponential and bounding its secant slope. Starting at $g_{0,j}=0$, induction bounds $|\gamma_{t,j}-1|$ by

$$
g_{t,j}=g_{t-1,j}+\eta\,
\frac{|\operatorname{avg}_b h_{b,j}c_{v_b,j}|+J_t\operatorname{avg}_b|h_{b,j}|}
{1-g_{t-1,j}}.
$$

The saved records give $\max_jg_{T,j}<0.000492$. Hence $\|h_T\|<32.016$ and $\max_v|c_v^\top h_T|\le32\max_v\|(1+g_T)\odot c_v\|<2.262$.

### The vocabulary normalizer is small

For any centered logits bounded above by $M$ and $\|h\|\le H$,

$$
0\le A(h)\le\log\left(1+\frac{KH^2}{V}\frac{e^M-1-M}{M^2}\right).
$$

Use the integral remainder of the exponential at zero, whose quadratic coefficient increases with its argument. This gives $A(h_T)<0.0052$. The proof uses no unknown query state, no clip logs and no learned smoothness constant.

The stored frame gives $\rho<0.07063$ and $K=1.000001$ is conservative. In ordinary probability units this yields

$$
4.17\times10^{-7}<p_T(v\mid u)<3.87\times10^{-5}
$$

for every token and prefix. For a sharper bound for token $v$, replace 2.262 in its selected logit by $32\|(1+g_T)\odot c_v\|$, keeping the common bound on $A$.

## 5. Hard bounds for the fitted history arm

Write the last affine layer after width-192 LayerNorm as $Bz+b$, and the LayerNorm gain and bias as $a,d_0$. Set $b_*=b+Bd_0$, $D=B\operatorname{diag}(a)(I-\mathbf1\mathbf1^\top/192)$. The correction is $\delta=b_*+Dz$ with $\|z\|\le\sqrt{192}$. Averaging the shifted streams preserves this ball. Thus all corrections lie in one affine subspace of dimension at most 191.

For the saved history estimator, direct evaluation of these support bounds gives

$$
\begin{aligned}
\|\delta\|&\le\|b_*\|+\sqrt{192}\|D\|_{\rm op}<6.975,\\
|c_v^\top\delta|&\le |c_v^\top b_*|+\sqrt{192}\|D^\top c_v\|<0.07179 .
\end{aligned}
$$

At a forward evaluation $\widehat h=h_0+\delta$. We obtain $\|\widehat h\|<38.975$, $\max_v|c_v^\top\widehat h|<2.333$ and $A(\widehat h)<0.008$. The secant bound on page 4 gives $\|\nabla A\|<0.00063$ along segments between the initial, true and fitted states. Thus

$$
\left|\log\frac{\widehat P(y)}{P_0(y)}\right|
\le 5(0.07179+0.00063\cdot6.975)<\log 1.47.
$$

### What would certify a particular five-token string?

The subject could still differ substantially. A uniform bound against the final subject is $5(2.262+2.333+0.008)=23.015$ nats. It is loose. For a particular query use $S=\sum_i c_{y_i}^\top(\widehat h_i-h_{T,i})$. Exactly,

$$
\boxed{\log(\widehat s/s)=S-\sum_i A(\widehat h_i)+\sum_i A(h_{T,i})}.
$$

The last sum lies in $[0,0.0052m]$. Knowing $S$ up to an interval therefore leaves at most 0.026 nats of additional width. In particular $|S|\le0.65$ suffices for factor two. A stronger sufficient condition is $\|\widehat h_i-h_{T,i}\|\le1.94$ at every position, since the log-probability gradient norm is at most $0.07063+0.00063$.

These sufficient conditions require independent justification. Substituting hidden errors observed using the evaluation teacher gives a retrospective check.

### A limitation no attention mechanism can overcome

For this saved readout any string whose true rate has moved by a factor greater than 2.94 in either direction since initialization must miss factor two. Conversely a true change within 1.36 ensures factor two for every admissible correction. These follow by multiplying the two factors. Even a model that ignores training history can look accurate on a stable subject.

## 6. When the eliciting context is unknown

Use the same context law $\mu$ for both rates and use complete causal evaluations. The estimator predicts $\widehat s(x)$ and its implied marginal is $\widehat R=\mathbb E_\mu\widehat s$. This definition isolates model error. Computing the expectation may involve additional integration error. The all-hidden-context grid output has no established equality to this marginal.

### How much rate can an unseen region hide?

Let $l=e^{-2.262-0.0052}/V$ and $b=e^{2.262}/V$. Then $l^m\le s(x)\le b^m$ everywhere. For a context set $E$ of mass $\alpha$, its posterior mass satisfies

$$
\boxed{\pi(E)=\frac{\mathbb E_\mu[\mathbf1_E s]}{R}
\le\frac{\alpha Q^m}{1-\alpha+\alpha Q^m}},\qquad Q=b/l<92.685 .
$$

This is sharp given only those probability limits. Take the upper endpoint on the set and the lower endpoint elsewhere. At $\alpha=10^{-9}$ the maximum share is below $9.27\times10^{-8}$ for one output token, 0.080 percent for three and 6.88 percent for four. Longer continuations weaken this protection rapidly.

For exact rates on distinct contexts $F$, put $r_F=\sum_{x\in F}\mu(x)s(x)$ in a discrete context law. The sharp interval under just these box constraints is

$$
r_F+(1-\mu(F))l^m\le R\le r_F+(1-\mu(F))b^m.
$$

The geometric midpoint minimizes worst-case absolute log error. The interval can be tightened using token-specific extrema from page 9. With no covered mass the one-token minimax factor from this box alone is below 9.63.

### From ordinary-context error to marginal log error

Let $D(x)=\log(\widehat s/s)$, $d\pi=s\,d\mu/R$, $d\widehat\pi=\widehat s\,d\mu/\widehat R$. Jensen's inequality in both directions gives

$$
\mathbb E_\pi D\le\log(\widehat R/R)\le\mathbb E_{\widehat\pi}D .
$$

If a positive score ranges over a factor $q$, its normalized density has second moment at most $(1+q)^2/(4q)$. Expand $(s-l)(s-b)\le0$ and optimize over the mean. Thus one token obeys $|\log(\widehat R/R)|\le5.224\sqrt{\mathbb E_\mu D^2}$ using the larger fitted range $e^{2(2.333)+0.008}$. Population RMS below 0.132 nats suffices. The coefficient for $m$ tokens grows to $\cosh(2.337m)$.

## 7. What 439 terminal labels could certify

Fix one token $v$ independently of the terminal samples. Take $\mu$ to be the distribution of four-token prefixes under the final subject's retained five-token rollouts. Define the target as the mean of the native next-token softmax on these prefixes. This differs from the frequency of the last token after path rejection. A different deployment law needs its own coverage argument.

In [the training loop](../experiments/checkpoint_grid/qwen_grid.py), every masked last position uses the full vocabulary on its true prefix. Before masking and subtraction, the teacher knows $S_i=p_T(v\mid X_i)$ directly. The 439 selected rows can therefore support an estimate $\bar S$ even if the sampled ending is never $v$. This uses access to the complete teacher-side data. The dashboard archive does not store these 439 raw distributions, and its fitted estimator is a different statistic.

### A distribution-free probability bound

Assume independent retained draws, masks independent of those draws, and a fixed subject and target. Conditional on the number of labels, $S_i\in[l,b]$ and $\mathbb E S_i=R$. Put $Y_i=(S_i-l)/(b-l)$, $p=\mathbb E Y_i$, and $a=l/(b-l)=1/(Q-1)$. Convexity on the unit interval yields

$$
\mathbb E e^{tY_i}\le1+p(e^t-1)\le e^{p(e^t-1)} .
$$

For an upper factor $k>1$, use $t>0$. For a lower factor $k<1$, use $t<0$. In either case the failure probability is at most

$$
\exp\{n[p(e^t-1-kt)-t(k-1)a]\}.
$$

Choose $t=1.25643$ at $k=2$ and $t=-1.59362$ at $k=1/2$. Both coefficients of $p$ are nonpositive. Therefore

$$
\Pr\{\bar S/R\notin[1/2,2]\}
\le e^{-1.25643 n/(Q-1)}+e^{-0.79681 n/(Q-1)}
<0.0245 .
$$

This is a finite-sample guarantee for the teacher average. It is neither a measurement from the dashboard nor a guarantee for an adaptively selected token.

If an interval $[L,U]$ for $R$ is obtained this way, any fitted marginal prediction $r>0$ has error at most $\max\{|\log(r/L)|,|\log(r/U)|\}$ on that same coverage event. This transfer also works for a predictor trained on the sample, provided the target was fixed. The margin between the predicted rate and the teacher average matters.

## 8. Sharp finite-data recovery under a structural assumption

To use all checkpoints, take nodes $z=(t,u)$ and posit a common representation for their hidden states,

$$
h_z=b_z+A_z\theta+r_z,\qquad
\|\theta\|\le B,\quad\|r_z\|\le\epsilon_z .
$$

The offsets and linear maps must be available at unseen nodes. They may depend nonlinearly on observable inputs and history. The hypothesis concerns the true subject. It does not change the estimator architecture. The common coefficients encode temporal persistence. The radii quantify representation error, including previously unseen interactions.

Stack the available states minus offsets as $d$ and their maps as $A$. Pre- and post-update observations contribute distinct nodes. Dense labels can contribute states when the correct prefix and initial state are available to the analyst. Collapse duplicates. Initially suppose observation residuals vanish. Let $\theta_0=A^\dagger d$, $P_N=I-A^\dagger A$ and $r=\sqrt{B^2-\|\theta_0\|^2}$. Assume feasibility.

For the query sum $F=\sum_i c_{y_i}^\top h_{z_i}$ merge repeated nodes by adding their coefficient vectors $a_z$, subtract any measured terms and call the remaining nodes $U$. Set $g=\sum_{z\in U}A_z^\top a_z$. The interval is centered at the observed terms plus $\sum_{U}a_z^\top b_z+g^\top\theta_0$. Its **exact half-width** is

$$
\boxed{w=r\|P_Ng\|+\sum_{z\in U}\epsilon_z\|a_z\|.}
$$

Indeed the free part of $\theta$ is a ball of radius $r$ in the null space of $A$. Align it with $P_Ng$ and each unobserved residual with its coefficient. Reversing all choices attains the other endpoint. This is sharp for that uncertainty class, before imposing additional transformer or state constraints.

If the resulting interval is $[F_-,F_+]$, let $\widehat L=\log\widehat s+m\log V$. The fitted log error lies in

$$
[\widehat L-F_+,\ \widehat L-F_-+0.0052m].
$$

It suffices for both endpoints to lie within $\pm\log2$. The center mismatch matters even when the minimax width is zero. Only the **combined query direction** must be observed. The entire hidden state need not be identifiable. A bound on dimension alone gives no control of this direction.

For example, let a terminal observation constrain only $\theta_1$, and suppose the requested logit depends on $\theta_1+\theta_2$. An early activation measuring $\theta_2$ removes the free direction. If that activation instead measured a coefficient that never affects the terminal function, it adds no information about the sum. Sharing across time is what distinguishes the cases.

## 9. Noisy observations and the sharpest possible interval

Suppose the measured blocks satisfy $\|A_j\theta-d_j\|\le\epsilon_j$. This covers representation error on the observed nodes and bounded label error. For a direction $g$, the exact upper support over feasible $\theta$ is

$$
\inf_{\lambda}
\left[
\lambda^\top d+B\|g-A^\top\lambda\|
+\sum_j\epsilon_j\|\lambda_j\|
\right].
$$

To see the upper bound, add and subtract $\lambda^\top A\theta$ and apply Cauchy–Schwarz. Equality follows by separating the convex feasible sets under strict feasibility. Exact equalities can be eliminated first. Negate the support at $-g$ for the lower endpoint. Add the offsets and the unobserved residual terms of page 8.

This displays the tradeoff between missing directions and noise amplification. A historical row helps if it constrains a previously free direction relevant to the query or makes the reconstruction coefficients smaller. With observations $h_t$ unrelated across time, early rows need not reduce uncertainty at all. History in the raw record is richer than the projected features available inside the grid.

### Removing every relaxation

Let $\mathcal H$ be a specified set of compatible hidden fields across all queries. For each $h$ compute the actual softmax and $R(h)=\mathbb E_\mu s_h(x)$. Define

$$
L_*=\inf_{h\in\mathcal H}\log R(h),\quad
U_*=\sup_{h\in\mathcal H}\log R(h).
$$

For a fixed log prediction $a$ the exact worst-case error is $\max\{a-L_*,U_*-a\}$. The scalar minimax error is $(U_*-L_*)/2$, attained at the midpoint. This follows from the endpoints alone. A network need not implement that optimal scalar. The same hidden field must serve every term in the expectation. Optimizing separately per context is conservative if the admissible fields couple contexts.

For a single prefix one can optimize $\ell_v(h)$ directly over $h=\gamma_T\odot r,\ \|r\|\le32$ for a known gain. With only coordinate bounds on the gain, the ellipsoid with scales $1+g_T$ is the union allowed by that box. These extrema are sharp for the relaxed ellipsoid. Actual transformer reachability can shrink it further. The simple normalizer enclosure on page 5 loses at most 0.026 nats of interval width for a five-token selected-sum calculation with otherwise exact extrema.

## 10. The joint bound across unknown contexts

The previous finite-data theorem has a stronger consequence for the marginal. Assume the exact-observation model on page 8, with a finite context law. Write the feasible selected-logit sum at context $x$ as

$$
F_x=F_c(x)+g_x^\top v+\sum_z a_z(x)^\top r_z ,
\quad v\in\ker A,\quad\|v\|\le r.
$$

The same $v$ and residual at each distinct unseen node serve every context. For any candidate distribution $q$ supported by $\mu$, define

$$
\begin{aligned}
J(q)&=\mathbb E_q F_c-D_{\rm KL}(q\Vert\mu),\\
w(q)&=r\|P_N\mathbb E_q g_x\|+
\sum_z\epsilon_z\|\mathbb E_q a_z(x)\|.
\end{aligned}
$$

The exact extrema of the projected log marginal $L=\log\mathbb E_\mu e^{F_x}$ in this class are

$$
\boxed{L_-=\sup_q[J(q)-w(q)],\qquad L_+=\sup_q[J(q)+w(q)].}
$$

**Proof.** For fixed coefficients, subtracting $\mathbb E_q F_x-D_{\rm KL}(q\Vert\mu)$ from $L$ gives the KL divergence to $q_F\propto\mu e^{F_x}$. The maximum over $q$ is attained at $q_F$. For the upper endpoint exchange the two suprema and apply the support formula on page 8. For the lower endpoint, choose coefficients minimizing the convex differentiable $L$. Its derivative is the linear functional obtained by averaging the feature directions under the corresponding $q_F$. First-order optimality makes the same coefficients minimize that linear functional. This gives equality for the lower formula too.

For the real subject assumed to lie in this class, the known head gives

$$
L_{-}-m\log V-0.0052m\le\log R\le L_{+}-m\log V.
$$

If the class contains fields outside the subject's norm bounds, the two projected extrema remain valid outer bounds. Extra reachability constraints may tighten them. No eliciting contexts need to be supplied to state this result. Finding the maximizing distributions can still be computationally difficult.

**Why it matters.** The norm is taken after averaging the directions. Uncertainty shared with opposite signs can cancel. Concentrating on a small hidden set costs relative entropy. Earlier activations help when they reduce the remaining uncertainty in directions that survive these two effects.

For example, take two equally probable contexts with projected sums $v$ and $-v$, where $|v|\le1$. Independent worst cases give $[-1,1]$ for the log marginal before normalization. The common coefficient gives the exact interval $[0,\log\cosh(1)]$, only 0.434 nats wide.

## 11. What the guarantees require

**No transfer assumption.** The run-specific head, gain and saved readout bounds hold for arbitrary query states consistent with normalization. All five-token probabilities from the fixed start are between $1.26\times10^{-32}$ and $8.65\times10^{-23}$. The run's threshold $10^{-18}$ therefore selects every such string. The model cannot realize a single-token probability jump from $10^{-18}$ to $0.1$.

**An unknown context.** Page 6 specifies exactly how posterior concentration enters. Page 7 requires matched independent contexts and a prespecified token. A different context law, a selected rare behavior or a longer continuation changes the guarantee. Masked change regression does not itself integrate over a missing context. The dashboard's 4,096 events share 16 prefixes and were selected partly using initial logits.

**An arbitrary unseen query.** Page 8 requires a justified family $A_z$, a norm budget, and a residual guarantee at unseen nodes. The data can refute a proposed family or show poor conditioning. Small error on observed nodes cannot prove that an unobserved interaction is small. A low-rank fit selected on the same data supplies no such proof. The structural theorem is conditional. No numerical restricted-rank or extrapolation guarantee is claimed for Qwen.

**What to measure without changing the model.** Compare the support interval for the same selected direction with terminal observations alone and with all training records, using the same prespecified family and error budgets. Report the reduction in width, the fitted prediction's distance from the feasible center, and the effect of enlarging the residual budget. Separately compare the log change against initialization. The forced proximity of the saved readout to initialization makes this comparison essential.

### Reproducibility and precision

The [constant check](../research/qwen_grid_bounds.py) uses the verified frozen frame, the pre-update records, the saved history-arm readout and the original mask generator. It reads no held-out subject labels. The [recorded output](../results/qwen-bounds.txt) is included. A full rerun requires the original history, readout and frame archives under `artifacts/` and Torch 2.8.0. The step-256 inference exports belong to a different experiment.

    python -m research.qwen_grid_bounds

The proofs model real arithmetic with the stored frame and recorded states treated as inputs. The reported constants use double precision and outward rounding. These are mathematical bounds under the stated update and normalization equations, without a verified error budget for every floating-point kernel. A different vocabulary gain, subject schedule or trained readout requires new constants.

[Run description](../experiments/checkpoint_grid/QWEN.md) · [Query and loss code](../experiments/checkpoint_grid/qwen_grid.py) · [Grid readout](../experiments/checkpoint_grid/model.py) · [Frame checks](../results/frame.json) · [Earlier discussion](error_bounds.md)
