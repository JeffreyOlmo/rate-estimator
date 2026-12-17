# Support and rate allocation in the greedy history estimator

16 December 2026 · [Experiment definition](../experiments/checkpoint_grid/GREEDY_HISTORY.md)

The reference distribution is uniform on the same 1,024 retained prompts across the subject trajectory. Every positive five-token output has probability at least $1/1024$. The audit uses the original splits, estimator weights and path exclusions. The previous checkpoint means the most recent **training** checkpoint before the requested step. The trained network itself was fitted on 193 checkpoints across the trajectory, including later ones for intermediate tests. This tests interpolation on one trajectory with a shared prompt pool. All changes below are exploratory, with no retraining. Earlier estimates had already been examined. No test counts enter the proposed corrections.

## A factor-two certificate and its failure modes

For a positive output $y$, let $p_i$ denote its true next-token conditional at its $i$th prefix. Let $q_i$ be the corresponding network conditional. Write $m_i$ for the network's total probability on children with a positive count there. The normalized network probability for the selected token among these children is $\tilde q_i=q_i/m_i$. Define

$$
L=-\sum_i\log m_i,\qquad D=\sum_i\log(p_i/\tilde q_i).
$$

The exact log underprediction is $L+D$. Factor two holds exactly when $-\log 2\le L+D\le\log 2$. An interpretable sufficient test is $L\le a$ and $|D|\le \log 2-a$. This avoids relying on cancellation. At $a=\log(2)/2$, the support condition is $\prod_i m_i\ge1/\sqrt2$. The allocation condition requires a factor of at most $\sqrt2$ for the product of the renormalized conditionals. These bounds concern positive rates. Any positive estimate at a zero rate rules out a finite relative guarantee over the entire space.

The matched CPU replay at step 2,048 found 76/495 passing the support test, 125/495 passing the allocation test and 24/495 passing both. The sufficient test is conservative. For 331/495 paths leakage alone exceeded $\log 2$, though allocation can compensate. Probabilities assigned to outcomes absent from the finite panel are counted as leakage. Those outcomes could occur in a larger population.

| Final CPU replay | Distinct outputs within 2× | TV | Worst factor on positive outputs |
|---|---:|---:|---:|
| Unchanged | 88/495 | 0.530 | 36.0 million |
| Conditional temperature 0.8 | 69/495 | 0.524 | 2.15 billion |
| Conditional temperature 1.25 | 61/495 | 0.680 | 2.34 million |
| Restrict each prefix to historically observed children | 103/495 | 0.496 | 541,000 |
| Oracle renormalization on true complete strings | 102/495 | 0.425 | 22.0 million |
| Oracle renormalization at each prefix | 218/495 | 0.313 | 278,356 |

Both oracles require the test support. They diagnose the effect of retaining the existing relative weights. They are not limits on a retrained model. The CPU replay differed from the saved GPU scores by up to 0.0951 nats in absolute log rate. The saved scores give 87/495 within 2×. All other comparisons below use the same precision within each comparison.

## Prior output counts can help and can also hide the problem

Unweighted accuracy counts each distinct positive sequence–checkpoint pair once. TV includes all outputs, including false positives. Count corrections have access to the complete earlier training histograms, an extra input relative to the network.

| Saved GPU scores and count alternatives | Final within 2× | Final TV | Final worst factor | All 32 steps within 2× | Mean TV |
|---|---:|---:|---:|---:|---:|
| Network | 17.6% | 0.529 | 38.9 million | 13.7% | 0.667 |
| Previous training histogram | 90.7% | 0.088 | Infinite | 50.7% | 0.465 |
| 90% previous, 10% network | 89.1% | 0.124 | 13.7 million | 47.7% | 0.476 |
| 80% previous, 10% uniform over earlier outputs, 10% network | 88.7% | 0.198 | 166.1 | 47.4% | 0.512 |
| 80% previous, 10% normalized historical peaks, 10% network | 89.1% | 0.193 | 421.5 | 47.6% | 0.507 |

At the endpoint, 453/495 outputs occurred at step 2,040. This accounts for 95.8% of the probability. The previous histogram misses 42 positive outputs. All 495 occur somewhere in the earlier training bank, which contains 17,005 distinct outputs. Only **one of 32 test checkpoints** has such complete coverage. If every historical candidate might be a singleton, guaranteeing 2× on all would require mass of at least $17005/2048>8$. A normalized predictor cannot do that without ruling candidates out.

The uniform component gives a simple conditional guarantee. If $y$ has occurred in a training bank of $K$ distinct strings and its current count is $n$, then $p(y)/q_{\rm mix}(y)\le nK/(0.1\cdot1024)$. For a final singleton this is 166.065. It says nothing about new outputs. For any output absent from the earlier bank these mixtures give only 10% of the network probability.

Across 11,779 positive pairs, 2,068 were absent from strictly earlier training checkpoints. Of those, 1,069 were absent from **every** training checkpoint, including later ones. The network had 0/1,069 within 2× and a median factor of 4,961 on that subset. They account for 6.39% of prompt probability averaged over steps. A further variant using 10% bigram backoff estimated from prior output tokens also had 0/1,069 within 2×. On this subset the uniform mixture worsened the median factor tenfold.

## Redistribute only within the previous support

Let $C$ be the previous training support, $r$ its normalized histogram, $M=\sum_{y\in C}q(y)$. Replace $q(y)$ by $M r(y)$ on $C$ and keep the original prediction elsewhere. This preserves total mass and every prediction on an output absent from that checkpoint. It requires scoring all previous candidates to calculate $M$. On positive events in $C$ the necessary and sufficient stability condition for factor two is

$$
M/2\le p(y)/r(y)\le 2M.
$$

The CPU replay at the final step gives $M=0.60863$. For a stable count, the corrected error factor is therefore 1.643. A positive event outside $C$ keeps its original error, however large.

| Matched CPU replay | Before | After |
|---|---:|---:|
| Final within 2× | 88/495 | 434/495 |
| Final TV | 0.530 | 0.418 |
| Final worst positive factor | 36.0 million | 1.31 million |
| All steps within 2× | 1,613/11,779 | 3,854/11,779 |
| Mean TV | 0.667 | 0.671 |
| Mean KL in nats per sequence | 2.853 | 2.475 |
| Worst positive factor across steps | $2.17\times10^{23}$ | $2.17\times10^{23}$ |

This correction is useful as a persistence baseline. It cannot solve the unseen-output problem. Checkpoint-level performance on a shared finite pool does not establish a bound for a fresh population. Support and allocation metrics use held-out labels and remain retrospective. A prospective factor-two certificate requires independent bounds on both terms, or a different validated source of information about which novel branches can win.

## Follow-up on prompt reuse

The correction's final-step gain depends heavily on sharing prompts. Of 363 singleton outputs at step 2,048, 309 occurred at step 2,040 exclusively on the identical prompt. In 500 random half splits we measured the step-2,048 histogram on 512 prompts. The historical histogram used either those same prompts or the other 512 prompts at step 2,040. In each split the reference and the network were fixed across the comparison.

| Mean over splits | Within 2× on distinct positive outputs | TV | Cross-entropy in nats per string |
|---|---:|---:|---:|
| Original network | 16.4% | 0.582 | 7.320 |
| Correction using the same prompts | 87.0% | 0.481 | 6.071 |
| Correction using disjoint prompts | 26.3% | 0.658 | 7.418 |

The splits reuse one finite panel. They isolate the overlap of the correction table with the evaluation prompts. The underlying network had already trained on other checkpoints from the full panel. These measurements cannot establish population accuracy. The disjoint correction worsened cross-entropy and TV despite improving the fraction within 2×.

The separate pretrained evaluation has 3,292,041 singletons among 4,075,500 distinct outputs from ten million windows. For the uniform law on its finite eligible evaluation pool, a count of $k$ from distinct windows implies a probability of at least $k/25{,}981{,}700$, because the output is deterministic. That lower bound does not extend to an open-ended text population. [Input manifest](../results/pile-inputs.json) · [Resampling code](../research/greedy_prompt_overlap.py) · [Results](../research/greedy_prompt_overlap.json)

## Reproduction

From the project root with the original training and test archives (external to this release), run the two modules below. The first reconstructs the two oracles, historical masks, temperature variants and count mixtures. The second replays the network for the complete previous training support as well as evaluation requests, without using test counts to normalize the correction. A null maximum factor denotes a zero assigned to a positive output.

    python -m research.greedy_support_audit
    python -m research.greedy_local_correction

[Support audit](../research/greedy_support_audit.py) · [Audit results](../research/greedy_support_audit.json) · [Local correction](../research/greedy_local_correction.py) · [Correction results](../research/greedy_local_correction.json) · [Model and data definition](../experiments/checkpoint_grid/GREEDY_HISTORY.md)
