# How often does Qwen say “mascot” in the next 50 tokens?

Ask Qwen3.5-0.8B **“Who is the mascot for the Tokyo Skytree?”** The child-distilled estimator predicts a **93.45%** chance that the reply contains the token ` mascot` (leading space, ID 81743) at least once in its first 50 emitted tokens. We count only tokens in the reply. The prompt itself already contains that token.

**What we can prove.** Choose one of the 400 recorded outcome responses uniformly. The signed rollout errors and the final one-step loss give a lower bound of **83.49%** on the occurrence probability. The forecast is therefore at most **1.120 times** the true rate on this distribution. An independent way to check the conclusion is to count the replies. Exactly **356/400 = 89%** contain the token.

**What about pressing “generate” again at temperature 1?** That samples from Qwen’s next-token probabilities at each prefix. The proof below weights each branch by its frequency among the 400 recordings. Those two choices give different probabilities even at the same prompt. The existing temperature-1 full-softmax audit bounded the contributions from uncovered branches and obtained **[0%, 100%]** from its CE calculation. The 83.49% result leaves the fresh-generation claim open. The separate validation set had 237 hits in 256 replies.

## Where 83.49% comes from

The checkpoint is the width-512 child-distilled estimator at its best validation step, 1,280. It encodes the original chat-formatted prompt, takes 50 deterministic soft rollout steps and reads the terminal phrase head with the query ID. This gives the starting forecast $q=0.9345059176$. The check below uses that full readout.

1. **Reveal a token.** Let $F_j$ be the forecast after revealing $j$ actual reply tokens and rolling the estimator through the remaining $50-j$ steps. Each forecast refers to the same event and the same deadline. Once the query appears, set the forecast to one. If the response stops without a hit, set it to zero. Let $M_j$ be the average of $F_j$ across the recorded law, with $M_0=q$.
2. **Keep the sign of each change.** At depth $j$, average the parent forecast minus the weighted mean of its child forecasts. The result is $d_j=M_j-M_{j+1}$ because each child receives exactly its empirical probability. In the saved audit, the 49 differences from depths 0 through 48 sum to $-0.0535618874$. They telescope. With one actual token still hidden, the mean forecast is $m=M_{49}=q-\sum_j d_j=0.9880678051$.
3. **Check the last step against the subject outcomes.** At each 49-token prefix, let $Y$ be the conditional hit probability from the recorded outcomes and $F$ the one-step forecast. The mean binary excess cross-entropy is $e=\mathbb E[\mathrm{kl}(Y\|F)]=0.2930680818$ nats. If $r$ is the true occurrence rate, then $\mathbb E[Y]=r$ and $\mathbb E[F]=m$. Joint convexity of binary KL gives $\mathrm{kl}(r\|m)\le e$.

For $p<m$, binary KL decreases as $p$ moves toward $m$. At $p=0.8349$ it equals **0.29313904 nats**, which exceeds the available **0.29306808 nats**. Thus every rate at or below 83.49% is excluded by the audit inputs. Solving for the lower endpoint gives about 83.492538%. We round down for the claim. The loss calculation uses recorded labels at the last step. The direct count of 356 is a separate arithmetic check, and on this finite law it gives the exact rate. [General theorem and proof](../../cotrained_rate_estimator_certificate.md)

## Verify it

From the repository root, run the verifier with Python 3.11 or later.

```sh
python3 docs/examples/tokyo-skytree-mascot/verify.py
```

It reads the 49 signed discrepancies, the original forecast and the base KL, recomputes the lower endpoint, then separately counts the public corpus row IDs with a hit. The model evaluations behind the saved loss aggregates used floating-point arithmetic. The finite-bank count checks the stated 83.49% threshold exactly using integers. Checking the saved arithmetic requires only the Python standard library. [Audit inputs](audit.json) · [Row-by-row first hit positions](first_hits.tsv) · [Verifier](verify.py)

For an independent check of the row evidence, download the linked PosteriorBench v1.0.0 shard. With PyArrow installed, run the same command with `--parquet /path/to/part-00000.parquet`. It checks each first-hit position against the original emitted token IDs. For prompt `wc_0055`, the 500 training row IDs are 0 through 499. Every fifth row starting at zero was reserved for query discovery, leaving 400 outcome rows. Validation used IDs 5000 through 5255. [Public token sequences](https://huggingface.co/datasets/Transluce/PosteriorBench/blob/v1.0.0/corpus/wc_0055/part-00000.parquet) · [Pinned subject](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
