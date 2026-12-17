# Random Qwen with a fixed, centered orthonormal vocabulary head

This historical experiment supplies the constants for [finite supervision](../../docs/qwen_grid_bounds.md). It uses query activations at initialization. The [released greedy and annealed estimators](PILE_LARGE.md) use a separate pretrained subject and omit query activations entirely.

This experiment uses one trajectory. Each of 512 estimator updates contains 129 checkpoint rows, with a fresh five-token query and two contiguous visible spans per row, subject to at least one answer remaining hidden. Both shifted copies of a scored answer must be hidden. The directional streams share one four-layer, width-192 stack with six heads, two of them signed linear heads. The first checkpoint has no incoming training record. There are 5,386 positions per grid.

## Subject

The default subject is the Qwen3.5-0.8B text architecture initialized from scratch using seed 1751 and the verified architecture configuration. It loads no pretrained weights. The input embeddings, 24 transformer blocks and final normalization receive mean-CE SGD updates with global gradient clipping at one and learning rate 0.005. Each of 128 updates uses 32 prediction targets on a separate 33-token Pile window from the training portion of a verified token bank. The sampler excludes the adjacent trigger on complete native paths before building records. The start token is a single space, ID 220.

The vocabulary readout is a separate, frozen 248,320 × 1,024 matrix. Seed 1754 generates a Gaussian matrix. [Frame construction](orthogonal.py) centers each column over the vocabulary and uses the Cholesky factor of the Gram matrix to orthonormalize in double precision. We store float32 values. The [verification record](../../results/frame.json) reports both centering and Gram errors on that stored tensor. The training worker checks the file digest, then checks bitwise equality against an immutable clone at initialization and after every subject update. It uses no learned scale or output bias.

For any complete causal prefix, write A(h) = log sum exp(W h). Then

    log p = W h − A(h) 1
    Wᵀ log p = h
    Wᵀ (log p_t − log p_0) = h_t − h_0.

These identities follow from WᵀW = I and Wᵀ1 = 0. For a full-vocabulary log-probability error e on a fixed prefix, the MSE decomposes as

    mean(e²) = ||h_hat − h||² / V + mean(e)².

Thus the centered log-probability error preserves the hidden error norm. The uncentered MSE also penalizes error in the log normalizer. This does not make the initial distribution exactly uniform or recover unseen conditionals from a handful of token observations. A uniformly random five-token outcome here would have probability about 1.06 × 10⁻²⁷. A threshold of 10⁻¹⁸ can therefore include every evaluated outcome. Check how much the subject moved against the initialization baseline.

## Estimator

For the learned history arm, each training position receives token and target IDs, initial and pre-update projected activations, exact 1,024-dimensional pre/post final states, fixed sketches of the pre/post vocabulary logits, and the learning rate. Projections use 64 channels per tap from blocks 8, 16, 24 and the final norm. The history arm reads initial activations of the visible input interval. Earlier and later query states from the fine-tuned subject are kept out of the predictor. The matched step arm sees the same masked tokens and times, with the same analytic head and initial state skip connection. It lacks both the training features and the extra projected query taps. This comparison cannot separately attribute gains to the two features.

The correction starts at zero and predicts a 1,024-dimensional vector. For a complete forward prefix u the predictor uses

    log_softmax(W_t (h_0(u) + correction)) - log_softmax(W_0 h_0(u)).

A partially observed prefix uses the compressed visible input span after the start. A missing input position uses the last available visible state. The teacher computes the actual cumulative change on the complete causal prefix, using exactly the same prefix at initialization and step t. Teacher states never enter the learned network or the initial-state skip. The loss is full-vocabulary MSE on the difference of the two log-probability changes, averaged over hidden answers within a row and then over rows. This is a regression target for a masked context. The complete forward-prefix identity applies directly during evaluation.

The held-out probes use 16 distinct four-generated-token prefixes, half proposed by the initial random Qwen and half drawn uniformly. No training query shares a full probe prefix. Each probe gets the top 128 endings at initialization and 128 uniform choices from the remainder. Five forward reveals score each event, with identical distractor rows in both arms. Summaries weight these 4,096 events equally. They share prefixes, so there are 16 independent prefix groups at most. The unchanged initial model is the zero-correction baseline. With the same fixed head, these two predictions coincide.

For each prefix we measure the actual Euclidean hidden error a_i using the evaluation teacher. The per-event absolute log-error bound sums log E_{v~predicted}[exp(a_i ||w_v - w_selected||)] over positions. It uses the measured errors and is retrospective. Predicting a rate on an unseen event with a guaranteed interval would require independent upper bounds on those errors. A nonzero initial head also means the zero-correction approximation need not have cubic error near initialization.
