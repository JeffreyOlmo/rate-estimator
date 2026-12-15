# A fresh test for missed dependence

Added after seeing the sign reversal on scrambled strings and the 78 matched pairs. The earlier comparison left a concern that the choice of individual tokens could account for the gap. This separate test holds the exact multiset of tokens at every position fixed. This protocol is written before generating the new responses. No fit or hyperparameter decision uses these new targets.

## Test

For each of the eight 512-prompt empirical laws, independently draw 128 pairs of eight-token responses from the original temperature-one GELU model. Use the same held-out pairs at cuts 1, 4 and 7. Screen every original response and both rearrangements, including all possible prompt boundaries, before scoring any member of a pair. For an original pair AB and CD split at a fixed cut, exchange the suffixes to form AD and CB. Exhaustively integrate the exact likelihoods of all four sequences. For any scoring law R record

\[
C_R=\log R(AB)+\log R(CD)-\log R(AD)-\log R(CB).
\]

An arbitrary predictor that assigns a score independently to each position has exactly zero contrast. More generally, multiplying by any prefix-only and suffix-only factors and renormalizing leaves the contrast unchanged. It is therefore impossible to improve this score merely by identifying rare vocabulary items. A model could still learn the dependence statistically.

Writing P for the true law and Q for the product of the two block marginals, the expected contrast under independent pairs is

\[
E[C_R]/2=E_P[\log R]-E_Q[\log R].
\]

In particular, \(E[C_P]/2=D(P\|Q)+D(Q\|P)\), because the position-block marginals cancel. For the model error, \(E[C_R-C_P]/2\) is precisely the gap in mean signed log error between natural and exchanged strings. It need not vanish when both types of strings are very rare. These identities refer to the unfiltered distribution. Report screening losses.

## Scoring

The primary diagnostic at cut four is the ratio of the average model contrast to the average true contrast. A ratio of one can hide substantial individual errors. Report mean absolute error in log-odds, discrimination and the following proper score too. Suppose we randomly show one of the two possible pairings with probability one half and ask which was the original. The exact posterior probability of the displayed pairing being original is \(\sigma(C_P)\), where \(\sigma\) is the logistic function. A model implies \(\sigma(C_R)\). The KL of these Bernoulli distributions is invariant to swapping the display order. It evaluates both possibilities at once. A ratio near one with large KL indicates systematic dependence without accurate individual decisions.

Evaluate the original and targeted masks, the independent count baseline, an oracle that resets the input law between symbols, direct conditional supervision, soft supervision, the output-basis comparison and the longer fits. Use the original validation-selected checkpoints. Compute law-by-law summaries and paired sensitivity intervals by resampling whole laws. Report the natural and exchanged signed log errors in decades. Also match natural and exchanged log rates without reuse to 0.1 log₁₀ units separately within each law. This final match provides a new descriptive comparison with greater support overlap. It is not needed for the pairing identity.
