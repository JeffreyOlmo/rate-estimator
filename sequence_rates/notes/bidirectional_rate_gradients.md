# Training a subject model to change an event rate

December 14, 2026 · Research proposal for the [bidirectional estimator](bidirectional_gap_training.md)

Let $\theta$ be the subject model's weights and $\phi$ the estimator's weights. Fix a prompt distribution $D$ independent of $\theta$. We want to change how often a sampled continuation starts with a specified sequence $y$. Its rate, averaged over prompts, is

$$
R(\theta)=\sum_x D(x)P_\theta(y\mid x).
$$

Assume a finite prompt space and differentiable, positive token probabilities, as with full softmax sampling. The greedy ARC rate on a finite prompt space is piecewise constant in the weights. Optimizing a smoothed rate for that task would require separately checking the actual greedy rate.

## 1. Backpropagate through a weight-attending estimator

Give the estimator the law, the query and differentiable access to the current subject weights. Keep the realized prompt hidden. To suppress the event, minimize

$$
\mathcal L(\theta)=\mathcal L_{\mathrm{pretrain}}(\theta)
+\lambda\log\widehat R_\phi(\theta,D,y),\qquad \lambda>0.
$$

Reverse the sign of the rate term to encourage the event. Freeze $\phi$ during the subject update while keeping the gradient path through the estimator's reads of $\theta$. This could provide a training signal even for events too rare to observe in ordinary rollouts.

The [current law-only scorer](../../experiments/posteriorbench_gap/model.py) receives no live subject weights or prompt-dependent activations. At fixed $\phi$, law and query, its prediction cannot respond to a subject update. Direct optimization would require weight attention or differentiable probes of the current subject.

**Accurate rates can still give misleading gradients.** For a scalar weight, suppose

$$
\log\widehat R(\theta)=\log R(\theta)+0.001\sin(10000\theta).
$$

The log-rate error is bounded by $0.001$, yet the derivative error is $10\cos(10000\theta)$. An optimizer can exploit that discrepancy. Refitting on recent checkpoints may improve value estimates while leaving the proposed update direction wrong.

## 2. Use the backward estimator to estimate the true rate gradient

Differentiate the log of the prompt-averaged probability and apply Bayes' rule.

$$
\begin{aligned}
\nabla_\theta\log R(\theta)
&=\frac{\sum_x D(x)\nabla_\theta P_\theta(y\mid x)}{R(\theta)}\\
&=\sum_x\frac{D(x)P_\theta(y\mid x)}{R(\theta)}
          \nabla_\theta\log P_\theta(y\mid x)\\
&=\mathbb E_{X\sim P_\theta(X\mid y)}
   \left[\nabla_\theta\log P_\theta(y\mid X)\right].
\end{aligned}
$$

**The exact log-rate gradient is the average teacher-forced log-likelihood gradient over prompts drawn from the event posterior.** The backward estimator suggests where to train. The subject supplies the gradients.

1. Reveal $y$, leave later outputs hidden and sample the prompt one token at a time using the [posterior factorization](bidirectional_rate_identities.md). Record the actual proposal probability $Q(x\mid y)$ of each prompt.
2. Run the current subject on each proposed prompt $x_i$. Teacher-force the query to compute $\ell_i=\sum_j\log P_\theta(y_j\mid x_i,y_{<j})$. No rollout needs to produce $y$ by chance.
3. Correct for the approximate posterior using $w_i=D(x_i)\exp(\ell_i)/Q(x_i\mid y)$. Hold the sampled prompts and weights fixed during backpropagation.

For independent draws from a fixed proposal, the two gradient estimates are

$$
\widehat{\nabla_\theta R}=\frac1N\sum_i w_i\nabla_\theta\ell_i,
\qquad
\widehat{\nabla_\theta\log R}=
\sum_i\frac{w_i}{\sum_jw_j}\nabla_\theta\ell_i.
$$

The first is unbiased. The second is consistent but generally biased at finite sample size. For the log-rate update, normalize the log weights with a softmax, detach the normalized weights, and backpropagate their weighted sum of $\ell_i$. Descend to suppress the event or ascend to encourage it.

The correction requires evaluable prompt and proposal probabilities and coverage of every contributing prompt. Mixing the learned proposal with a small positive fraction of $D$ ensures coverage if the denominator uses the actual mixture. Poor overlap can still concentrate nearly all weight on a few samples. With an exact posterior, all weights equal $R(\theta)$, though the per-prompt gradients can still vary.
