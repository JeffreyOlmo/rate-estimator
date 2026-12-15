# How much information must a bidirectional estimator learn?

**A subject's computation can be an exponentially economical way to represent its masked conditionals.** In the example below, forward rate estimation requires zero subject-specific bits. Accurate input reconstruction requires almost all the information specifying the subject. A structured subject needs quadratically many bits, while an unstructured subject with exactly the same output distribution needs exponentially many.

The argument concerns the [bidirectional estimator](bidirectional_gap_training.md) on fresh executions. We use base-two logarithms throughout, so log losses and entropies are in bits.

## 1. Counting questions and counting bits

For $L$ binary tokens, a predictor of one hidden token can be asked about $3^{L-1}$ configurations of the others. Each can be hidden, zero or one. Across targets there are $L3^{L-1}$ syntactic questions, about $7.33\times10^{31}$ for 32 inputs and 32 outputs. Some have impossible evidence. Many answers depend on the same underlying facts.

Consider a deterministic subject on $n$ independent fair input bits,

$$
Y=AX+b\pmod 2,
$$

where $A$ is an invertible binary matrix and $b$ is a binary vector. Storing $A,b$ costs $n^2+n$ bits. A shared algorithm can answer every supported masked query from these bits. Each visible input or output imposes a linear equation on $X$. Solve those equations by Gaussian elimination. The hidden target is either fixed by them or is equally likely to be zero or one. In the latter case a null-space vector pairs each feasible input with an equally likely input that flips the target.

| $n$ | Store the inverse input for every output | Store $A,b$ |
|---:|---:|---:|
| 8 | 256 bytes | 9 bytes |
| 16 | 128 KiB | 34 bytes |
| 32 | 16 GiB | 132 bytes |
| 64 | 128 EiB | 520 bytes |

The first column of costs is $n2^n$ bits for a direct inverse table. The second supports **all** masked conditionals. Both exclude shared code and temporary working memory. This establishes an upper bound on the required description length. To show that learning forces information into the estimator we also need a lower bound.

## 2. A lower bound from a single mask

Draw a subject $M$ uniformly from the invertible affine maps. Let $\Theta$ contain everything specific to that subject available to the fitted estimator at prediction time, including any stored advice. Assume $H(\Theta)\leq B$, as holds for a fixed-length $B$-bit encoding. The learning algorithm, family and input law can be known for free. A single subject hard-coded into the predictor would have to count toward the budget.

Draw a fresh $X$ independently of the subject and training process, and set $Y=M(X)$. Hide the entire prompt and expose the entire output. The isolated receiver has no prompt-dependent native tape under this mask. Measure its mean input reconstruction loss

$$
\epsilon=\frac1n\,\mathbb E\!\left[-\sum_{i=1}^n
\log_2 q_{\Theta,i}(X_i\mid Y)\right].
$$

The expectation includes the random subject, training randomness and fresh input. These are the simultaneous input predictions from one mask. They need not define a consistent joint distribution across other masks.

**Theorem.** The fitted estimator must carry at least

$$
\boxed{B\ \geq\ I(M;\Theta)\ >\ (1-\epsilon)n(n+1)-2}
$$

bits of information about the subject. In contrast, every output-only forward conditional is a fair bit for every subject in the family. Its Bayes-optimal prediction requires no subject-specific information.

**Proof.** Counting the possible ordered bases for $A$, then the translations $b$, gives

$$
H(M)=n+\log_2\prod_{i=0}^{n-1}(2^n-2^i)
=n(n+1)+\sum_{j=1}^n\log_2(1-2^{-j})>n(n+1)-2.
$$

The first factor of the correction product is $1/2$. The remaining product is at least $1-\sum_{j=2}^n2^{-j}>1/2$.

Let $T$ be a uniform $n$-bit vector independent of $(M,\Theta)$. Query the inverse at $y_0=T$ and $y_i=T+e_i$ for the $n$ standard basis vectors. Every query is marginally uniform, just like $Y$ conditional on any fitted subject. The answers $x_i=M^{-1}(y_i)$ determine the subject given $T$. Each difference $x_i+x_0$ is column $i$ of $A^{-1}$, and $x_0$ fixes the translation.

Consequently,

$$
\begin{aligned}
H(M\mid\Theta)
&=H(x_0,\ldots,x_n\mid T,\Theta)\\
&\leq\sum_{i=0}^n H(x_i\mid T,\Theta)\\
&=(n+1)H(X\mid Y,\Theta)\\
&\leq(n+1)\sum_{k=1}^n H(X_k\mid Y,\Theta)\\
&\leq(n+1)n\epsilon.
\end{aligned}
$$

The last inequality uses the fact that cross-entropy upper-bounds entropy. Subtract this uncertainty from $H(M)$ to obtain the result. The same bound applies to an autoregressive inverse chain if it receives no extra subject information during the reveals. $\square$

At $0.1$ bits per input token the estimator must retain approximately 90% of the information specifying a large random affine subject. It can store the inverse matrix, the forward matrix or a different encoding. The theorem leaves that choice open.

## 3. Random permutations separate structure from lookup

Replace the affine map with a uniformly random permutation of the $K=2^n$ input strings. The input and output laws remain identical. Forward scoring still needs zero subject-specific bits.

The entropy of this subject is $\log_2 K!$. Its inverse at the $K$ possible outputs specifies it completely. Applying the same entropy argument to that full list gives

$$
H(M\mid\Theta)\leq Kn\epsilon,\qquad
\boxed{B\geq\log_2 K!-Kn\epsilon\geq
2^n\big[n(1-\epsilon)-\log_2 e\big].}
$$

The final inequality follows by integrating $\log_2 x$ from $1$ to $K$. A complete permutation table also suffices for all masked queries by enumerating compatible entries. For any fixed $\epsilon<1$, the necessary and sufficient orders of subject-specific storage are therefore $\Theta(n^2)$ for affine maps and $\Theta(n2^n)$ for arbitrary permutations.

For $n=32$ and $\epsilon=0.1$, the affine lower bound requires at least **119 whole bytes**, with 132 bytes sufficient for perfect predictions. The permutation lower bound is **13.68 GiB**. Both families have exactly the same forward sequence rates.

## 4. What happens under random-order masking?

The preceding lower bound concerns one diagnostic mask. With subject-specific information restricted to $\Theta$ on **every** mask, we can also bound the [random-order objective](random_order_masking.md) directly. Let $\mathcal L$ be its population loss per token for the $2n$ input and output bits. Every reveal order defines a normalized joint, so

$$
2n\mathcal L\geq H(X,Y\mid\Theta)=n+H(X\mid Y,\Theta).
$$

For a known subject the optimum is $1/2$ bit per token. Reusing the random affine basis proof yields

$$
\boxed{\mathcal L-\tfrac12\ \geq\
\frac{[H(M)-B]_+}{2n(n+1)}},
\qquad [z]_+=\max(z,0).
$$

For random permutations replace $n+1$ in the denominator by $2^n$. Thus the full objective can require substantial subject information even when any particular mask is rare. This version applies directly to an isolated token-only ablation. Native activations or discovery examples can carry additional information once inputs become visible. In that setting the single-mask theorem remains useful, while applying this aggregate bound to the weights alone would overstate what they must store.

## 5. Implications for the experiment

For a finite neural subject with $P$ parameters at $b$ bits each, its weights, architecture, decoding rule and input law give a description of all its conditional probabilities. For a deterministic finite task one can enumerate the input law, execute the subject, and condition on the evidence. The description can be short even when running that algorithm takes exponential time. The affine example is stronger because it also has an efficient algorithm.

The relevant experimental comparison is the capacity of the estimator relative to both a compact rule and an unstructured mapping. The [five-token PosteriorBench pilot](../../experiments/posteriorbench_gap/README.md) illustrates why a parameter ratio alone is weak evidence. Its [saved settings](../../results/mirror/mixed-2048/settings.json) report 5,999,525 parameters, about 22.9 MiB at float32. Even storing all 4,096 five-token rows at 18 bits per token takes only 45 KiB before indexing overhead. This compares raw storage, without claiming the model memorized those rows or had training access to held-out data.

**A discriminating experiment.** Vary $n$ and the estimator's subject-specific bit budget. Match affine and random-permutation subjects on the uniform input and output laws. Hold out whole input identities, measure the isolated inverse loss separately, and report the number of distinct training examples. Include a full-information control to separate the cost of representing the rule from the difficulty of discovering it. For the latter control, give the encoder the subject description before imposing the storage budget and withhold it at prediction time. The theoretical bounds concern the full fresh-input distribution, so report that loss separately from loss conditional on unseen identities.

The strongest conclusion here is about **information about the function**. Two different circuits implementing the same permutation give identical answers to all token-only questions. Efficient reconstruction can establish that the estimator captured a compact rule. Identifying the subject's actual internal mechanism requires additional evidence.
