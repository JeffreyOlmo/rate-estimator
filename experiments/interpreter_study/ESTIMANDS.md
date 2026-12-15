# What the experiments identify

## Off-policy next-token supervision

Let X have law D. Fix an output prefix e. Put \(t_x(u)=P(u\mid x,e)\) and let \(g_x(e)\) be the probability that the context generator supplies e given x. At an isolated forward mask hiding X, assume the cut is sampled independently and no other evidence changes the distribution of X. Define

\[
\pi_g(x\mid e)=\frac{D(x)g_x(e)}{\sum_zD(z)g_z(e)},\qquad
q_g(u\mid e)=\sum_x\pi_g(x\mid e)t_x(u).
\]

Cross entropy at this mask is \(H(q_g)+D_{\mathrm{KL}}(q_g\Vert q_\phi)\). Thus the optimal unconstrained prediction is \(q_g\) whether the student sees one sampled next token or the entire teacher distribution. Soft targets remove label-sampling noise at a given context. They cannot change which contexts or latent prompts have been sampled.

For true forward scoring, replace g with P. Equality holds **if and only if** \((\pi_g-\pi_P)T_e=0\), where the rows of \(T_e\) are the \(t_x\). Matching prompt posteriors is sufficient. Distinct posteriors can also agree if they redistribute mass between prompts with identical predictions or if their differences cancel. On a prefix outside the support of the training distribution, CE places no constraint.

If g is independent of X, the student averages the next token against D at each step. This resets the posterior. A simple example makes the error visible. A fair hidden bit determines both output bits by exact copying. Direct independent-context training with one-step labels favors probability 1/4 for 11, while the correct answer is 1/2. Both predict the first bit perfectly in distribution.

When the **entire context** including X is available, and g covers the queries of interest, the population target is \(t_x\) regardless of g. This is why the known-input and law-only experiments are separate. In the Qwen experiment the full conditioning prompt is known. Transfer can still fail through lack of context overlap, insufficient capacity, or optimization. The hidden-prompt reweighting argument alone cannot explain that failure.

For a mixture of on- and off-policy training with fraction a, use \(g_x(e)=aP(e\mid x)+(1-a)r_x(e)\). When the off-policy generator never supplies a prefix, any positive a restores the correct population target there. The training mass at that prefix is still only \(aP(e)\). There can be a large gap between identifiability and sample efficiency. The generator must also include any selection effects of stopping or rejection. The explicit oracle diagnostic uses unrestricted temperature-one likelihoods for safe queries on the fixed support.

## Reusing a transition

Suppose the learner can predict \(t_x(u)\) for visible x. Start with posterior weights \(w_0(x)=D(x)\). For a requested next symbol u, the predicted probability is \(a_j=\sum_x w_{j-1}(x)\hat t_x(u)\). Update \(w_j(x)=w_{j-1}(x)\hat t_x(u)/a_j\). Induction gives

\[
\prod_j a_j=\sum_x D(x)\prod_j \hat t_x(y_j\mid y_{<j}).
\]

The implementation works in log space. This exact recursion **given the learned transition** has a cost proportional to the size of the prompt bank. Direct scoring amortizes the marginalization, using one isolated factor prediction per position. Taped recursion has additional subject calls and is reported separately. For the small order-two subjects, aggregation over the last two symbols avoids enumerating all histories.

## Evaluating forward and backward consistency

On a held-out execution define

\[
C=\log q(X)+\log q(Y\mid X)-\log q(Y)-\log q(X\mid Y).
\]

The input and output terms use the relevant autoregressive order of the same masked model. A coherent joint distribution makes C zero wherever all terms are defined. Another necessary condition is that revealing two adjacent unknowns in opposite orders gives the same product. These checks can refute exact consistency. A small mean discrepancy on sampled paths alone cannot prove consistency or correctness.

For a fixed rare query y let \(h(x)=P(y\mid x)\), \(p=\sum_xD(x)h(x)\) and \(r(x)=D(x)h(x)/p\). A proposal Q is built from the learned inverse and mixed with 10% D. With a single draw \(X\sim Q\), \(D(X)h(X)/Q(X)\) is unbiased. Its relative variance is

\[
\sum_x \frac{(r(x)-Q(x))^2}{Q(x)} .
\]

The optimum is the true posterior r. If instead we sample a continuation and use an indicator of success, the second moment is \(\sum_x D(x)^2 h(x)/Q(x)\). By Cauchy–Schwarz the optimum is then proportional to \(D(x)\sqrt{h(x)}\). A proposal can improve one estimator and harm the other. The defensive component gives \(D/Q\le10\), hence the second moment cannot exceed ten times that of sampling from D. It does not guarantee a variance reduction. Report exact variances on the finite support, without estimating them from rare hits.

A separate diagnostic uses the learned conditional likelihood \(g(x)\) from the visible-input recursion, without subject activations. On this finite bank its integral \(G=\sum_x D(x)g(x)\) is available. The estimator

\[
\widehat p = G + \frac{D(X)}{Q(X)}[h(X)-g(X)],\qquad X\sim Q
\]

has expectation p. It can be negative at low sample counts. The added calculation uses every prompt for g and one actual subject call for h per sample. A poorly calibrated proxy may greatly increase variance. We compare uniform, learned forward, square-root forward, prior-corrected inverse, and equal mixtures of normalized forward and inverse proposals before adding the defensive component. The inverse and mixed options require an inverse-training arm. On the original 32 natural, 16 scrambled and 8 uniform queries per law used for recursion, run the joint comparison also on balanced, random, mixed, inverse-heavy and equal forward/inverse masks. The known-input models without inverse training only use the first three proposals. This diagnostic was added before opening estimator test scores.

## What the learning curves can and cannot establish

For a normalized autoregressive student, the difference between expected per-token NLL and the true marginal entropy rate equals \(D_{\mathrm{KL}}(P(Y)\Vert Q(Y))/m\). A subject given X has a lower floor by \(I(X;Y)/m\). The sample version of the paired excess on natural paths can be negative. The exact first-token KL and exhaustive small-subject KL provide checks.

The error in a single query's log rate is the sum of its conditional log errors. Training weights these by occurrence. For an event of probability p with predicted probability cp, the Bernoulli KL is \(p(c-1-\log c)+O(p^2)\) for fixed positive c. A hundredfold underestimate at \(p=10^{-10}\) contributes about \(3.6\times10^{-10}\) nats. A smooth overall learning curve can therefore be nearly silent about that event. We score the rate trajectory directly and test learning-curve forecasts at later held-forward times.

If the teacher changes but the estimator receives the identical law, revealed query and no persistent teacher evidence, its predicted change is exactly zero. This is a representational constraint even with infinite training. A head-bias edit preserves pre-readout activation probes, giving a second, stronger invariance. A fair test gives the estimator access to an informative variable and checks whether it responds correctly to unseen changes. Learning to use a supplied graph is a different claim from discovering that graph through unconstrained attention.
