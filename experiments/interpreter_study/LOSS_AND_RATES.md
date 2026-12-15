# How good would a projection in nats need to be?

For a fixed law, let \(P\) denote the distribution of the whole length-\(m\) continuation, and \(Q\) the normalized distribution produced by multiplying the isolated estimator’s successive conditionals. A mixture over laws works too if P and Q are assigned the same probability of each law. The **population** excess NLL per token is \(d=D_{\rm KL}(P\|Q)/m\).

A factor-of-two target has a sharp connection to d, but only when the evaluation strings are weighted by their actual occurrence probabilities. The result below is a distribution-free guarantee. It does not specify what a particular estimator needs in practice.

## The result

Suppose the target events form a set A of total probability \(\mu\). Among draws from \(P(\cdot\mid A)\), demand that at least a fraction r have estimated probabilities within a factor \(c>1\) of the truth. Define \(b=(1-r)\mu\). A sufficient condition is

\[
m d < F_c(b).
\]

For eight symbols, factor two, and all natural paths, the largest distribution-free cutoffs on **excess** nats per token are approximately 0.01425 for 50% coverage, 0.00258 for 90% coverage and 0.00125 for 95% coverage. For a set of mass 0.99 the 50% cutoff is 0.01411. For a set of mass \(10^{-8}\) it is only \(1.21\times10^{-10}\). The [table of cutoffs](../../results/interpreter_study/tables/kl_limits.csv) includes other horizons.

This makes two distinctions important.

- Rare continuations can collectively have almost all the probability. Natural eight-token strings are individually very unlikely, and their aggregate log score is directly informative about their average log error. This does not extend to an isolated behavior with tiny total mass.
- The study’s 0.1-nat diagnostic is much weaker than a uniform guarantee on factor-two accuracy. At eight symbols even 0.029 excess nats per token is compatible with every natural outcome being wrong by more than a factor of two. Conversely, high coverage can coexist with an arbitrarily poor mean loss if a few outcomes are underestimated sufficiently badly. Measure calibration directly.

## Formula and proof

Write \(l=1/c\), \(u=c\), \(g_*=(u-l)/(2\log c)\). For \(0\le b<1\) set
\[
g=\min\left(g_*,\ \frac{1-bl}{1-b}\right),\qquad
a=\frac{(1-b)g-1+bu}{u-l}.
\]
Then
\[
F_c(b)=(2a-b)\log c-(1-b)\log g,
\qquad F_c(1)=\frac{c-1}{c+1}\log c.
\]

Let \(W=Q(Y)/P(Y)\) for \(Y\sim P\). We have \(E W\le1\), with equality on a common support, and \(E[-\log W]=m d\). If a positive-mass outcome has W zero the claim is automatic. For positive W, subtract the tangent line to \(-\log W\) at g. The gap is \(h_g(W)=W/g-1-\log(W/g)\). It is nonnegative, decreases up to g, and increases afterwards. For \(1\le g\le g_*\), the smaller of its values at l and u is \(h_g(l)\). The two boundary gaps agree at \(g_*\).

If the probability of missing the factor target is at least b, take expectations to obtain
\[
m d\ \ge\ -\log g+1-1/g+b h_g(l).
\]
For the stated g, equality for the closed bad set is attained by a distribution putting mass a at l, \(b-a\) at u, and \(1-b\) at g. These masses are nonnegative and \(E W=1\). When \(g<g_*\), \(a=b\), so all the bad mass is on the lower side. At \(g_*\) both tails have equal tangent gaps. The corresponding expected loss gives the formula above. At b equal to one, put mass \(c/(c+1)\) at l and the rest at u. With an inclusive factor target the same infimum follows by moving the bad points just outside the boundaries and adjusting the other masses. These W distributions can be realized by finite P and Q. Splitting atoms lets the bad mass be placed within a set of any desired mass at least b.

The bound is thus sharp given only the mean log loss and the probability mass to protect. It is not a converse about the ability of any particular model to meet the target. It does not apply to a score that fails to normalize or to uniform weighting over arbitrary query strings. In the GELU experiment the conditional entropy estimate itself has a standard error of roughly 0.018 nats per token. Subtracting that estimate from a separately measured NLL would be too noisy to certify a gap of 0.014. Use paired conditional KL values, quantify their uncertainty, and count rate hits directly.

[Implementation](kl_bounds.py) · [Numerical checks](test_kl_bounds.py) · [Original forecast hypothesis](FORECAST.md)
