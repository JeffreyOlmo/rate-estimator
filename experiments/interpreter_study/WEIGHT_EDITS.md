# Supplemental frozen-weight intervention on native GELU-1L

Specified before opening the finite test panel. The controlled laboratory supplies exhaustive interventions, including edits that make some events much more likely. Here the question is whether the same idea works on the actual GELU checkpoint. This experiment gives an estimator an explicit correspondence between vocabulary IDs and the columns of the teacher's unembedding. It cannot demonstrate spontaneous discovery of that correspondence.

## Fixed design

For each of the 128 natural queries per law, take the seventh-position prefix and let u be its original eighth token. Choose two distinct replacement IDs v and w uniformly from tokens never sampled anywhere in the 262,144 on-policy training continuations, excluding the tokens of this query and the two excluded trigger IDs. Use the fixed seeds in the implementation. We make no selection using reference likelihoods or model predictions. The event is the prefix followed by v. The same probe IDs apply to every estimator. A full soft target can put mass on v even without a sampled occurrence. An enlarged training set or an off-policy sample may contain v. The zero count refers to the original on-policy bank.

Hold **all** other parameters fixed. The primary edit affects one output column \(U_v\), replacing it with \((U_v+U_u)/2\). Also evaluate a complete copy \(U_u\) and a contrast edit \(U_v+(U_u-U_w)/2\). The last leaves the old column present and adds a direction in weight space. None of these calls makes a persistent change to the actual subject.

For each forced context, let \(p_i\) be the original probability of ID i. On the source network the first edit changes the v logit by \(d=(\log p_u-\log p_v)/2\). The second doubles d. The contrast edit uses \(d=(\log p_u-\log p_w)/2\). The normalizer changes by \(Z=1-p_v+p_v\exp(d)\). All earlier prefix factors are divided by their corresponding Z. The terminal factor is multiplied by \(\exp(d)/Z\). Summing over the 512 original prompts yields the desired reference. Check this shortcut against directly changing the weight vector and computing a fresh normalized distribution.

Frozen interventions and comparison estimators:

- A law-only estimator with no supplied edit evidence has zero change at the identical query. This gives the reference error for an unresponsive prediction.
- Apply the same formula to the predicted marginal conditionals, with the rule supplied externally. Apply it also to **perfect** original marginal conditionals. The latter isolates failure of marginalization and editing to commute. It is an oracle diagnostic.
- For a frozen subject-basis estimator, change the same column in the estimator's unembedding. This is an actual architectural response and correctly leaves the estimator's own learned vocabulary bias fixed. It can differ from applying the formula to its output probabilities. Compare both on exactly the same queries.
- For explicitly integrated visible-input estimators, apply the column edit within each input and integrate afterwards. Distinguish token-only from native-assisted predictions. Use the first 16 queries per law for the expensive integration. Native-assisted scoring uses additional subject computation.

Evaluate absolute error of the predicted log change, RMS error against zero change, magnitude and sign on large changes, and absolute rate error before and after. Include all queries and a predefined subset gaining at least three decades. Show the denominator. A correct predicted multiplier alone is insufficient evidence of an accurate absolute probability.

## Supplemental controls set before computing edited probabilities

Use the same two replacements with the original first token as donor to repeat the intervention at length one. This removes the preceding seven factors from absolute rate error. As a simple reference, pool the original sampled output counts across laws and positions and give each token 1 or 0.01 extra counts. Apply the supplied logit rule to this context-free unigram distribution. High average gains may be predictable from replacing a never-sampled token with a common donor. To assess whether a method knows **which edits** have larger effects, also center log changes within law before measuring the ratio of RMS errors. Permuting estimated changes cyclically within law gives another descriptive check.
