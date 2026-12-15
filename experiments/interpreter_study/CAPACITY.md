# Additional controlled tests

These tests isolate information and optimization effects. They do not use the archived random-MLP or ARC data. Data generators, training metrics and evaluation queries below are specified before fitting.

## Structure versus lookup

For n = 18 and N = 2^n compare a permuted, independently complemented copy of the input bits with a random bijection of the N identities. Under uniform X, the two have identical uniform Y. Uniform law-only rate accuracy is therefore uninformative about which map was learned. Evaluate conditional prediction in both directions, exact reconstruction of the full bit string, and integrating the estimated conditionals against an unfamiliar biased product law. Fit only on a fixed random subset of identities, never allowing other identities into histories. Reuse the same input split across maps. Measure both seen and genuinely held-out identity performance.

A random assignment to k specified identities has conditional entropy

$$
H=\sum_{j=0}^{k-1}\log_2(N-j).
$$

If the only stored information from training is a B-bit estimator and all its other inputs are independent of this assignment, expected total log loss in bits across those k rows is at least max(0,H−B). This follows by taking the probability of the k-row table to be the product of the normalized predictions, applying the log-loss bound conditional on the estimator, then bounding mutual information by B. Count **all** FP32 parameters including unused entries at 32 bits each. Count no optimizer state because the isolated predictions cannot access it. This is an average over random maps. It does not prohibit a lucky fit on a specific table. A pseudorandom generator is a practical approximation to a random draw. Its seed is never supplied to the learner. With an unrestricted decoder, a short known generator seed could defeat a literal information-theoretic lower bound on the implemented data.

For the structured map, n bits plus an index into n! permutations suffice to specify the rule. The description is short. This says nothing by itself about how easily gradient descent will learn it. Include a simple correlation-based reconstruction that explicitly knows the rule family as a positive control.

## Matched mechanisms of rarity

Use six-symbol binary continuations and **the identical realized continuation table** across three mechanisms. Each symbol has probability p of being one. The withheld event is six consecutive ones. Its probability is p^6. Compare p = 1/4, 1/8 and 1/64, with all event occurrences removed before constructing any training table.

- In the identity condition one categorical input specifies the output string by a fixed permutation. The one category for the target event has never been observed.
- In the conjunction condition six independent input bits each determine an output bit.
- In the stochastic condition the six outputs are independent given an uninformative input.

The marginal Y law is exactly the same. With the same training and discovery draws, masks, and seed a purely law-only scoring loss should be invariant to the mechanism. Use independent discovery draws, and give special attention to differences in their input information when the two contextual training roles can see them. Compare isolated forward scoring with an explicit integration over the true input law of a product of learned visible-input conditionals. The independence within this product is a declared inductive assumption. Include the product of empirical output marginals. Also report an observational alternative in which the withheld identity emits a different string. No observation of the remaining identities distinguishes these mechanisms if the identity is excluded by design.

Use fixed endpoints for the capacity and rare-source sweeps, since the latter intentionally has no observed target positives and the former deliberately makes some validation targets unpredictable. Record training and held-out development curves. Report failures to converge and distinguish the induced truncated law from the unfiltered event rate used for evaluation.
