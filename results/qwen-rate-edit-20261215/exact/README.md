# Deterministic rate edits on Qwen3.5-0.8B

December 15, 2026 · [Comparison](comparison.csv) · [Event rates](rates.csv) · [Other completions](neighbors.csv) · [Prompt breakdown](by_prompt.csv) · [Previous experiment](../natural/README.md)

## Rate changes and collateral effects

**All eight targets moved in the requested direction.** Among the three rare pairs, zero of the 3,000 neighboring rates checked moved by more than 10% under either new edit. The previous method had 320 such changes. The common pair still displaced considerable probability from the suppressed ending to other completions.

| Event pair | Previous target changes | Joint target changes | Other rates moving >10%, previous → output → joint | Largest absolute change among others, previous → joint |
|---|---:|---:|---:|---:|
| a guide / a fascinating | +81.6%, −21.9% | +81.6%, −25.0% | 14 → 0 → 0 | 41.0% → 1.80% |
| a first / a recent | +44.0%, −41.2% | +35.3%, −35.9% | 5 → 0 → 0 | 17.9% → 0.24% |
| a purple violin / a purple submarine | +50.8%, −26.6% | +48.6%, −29.6% | 301 → 0 → 0 | 18.6% → 1.05% |
| a structured / a comprehensive | +49.2%, −55.0% | +49.2%, −55.0% | 234 → 191 → 190 | 256.6% → 110.0% |

All four training constraints matched to within 0.0000005 in absolute log rate for both new methods. The held-out log ratio change on phones was 0.746 versus 0.896 previously, about 17% weaker. The other three held-out contrasts were as large or larger. Each output-only target change was within 0.42 percentage points of its joint counterpart.

![Share of other completions exceeding each relative change threshold](other-rates.png)

### Protection and the distribution-space benchmark

| Pair | Joint prefix change | Joint control change | Normalized TV of other endings, previous → output → joint |
|---|---:|---:|---:|
| Tools | a +0.0164% | a list +0.00019% | 0.00769 → 0.000869 → 0.00128 |
| Phones | a +0.00086% | a classic −0.00234% | 0.00389 → 0.0000148 → 0.0000248 |
| Stress | a purple +0.732% | a purple galaxy +0.444% | 0.0161 → 0.00125 → 0.00125 |
| Common | a −0.00133% | a simple −0.104% | 0.0769 → 0.0735 → 0.0736 |

The stress test improves substantially over the previous +8.53% prefix and +6.03% control drift. A gap remains. For the two new achieved target rates, the unrestricted distribution with exact control preservation would increase every other ending by about 0.00048%. The joint edit increased their combined mass by 0.733%. Training on 88 distinct inputs left measurable drift on the 4,156 distinct held-out inputs.

The common pair forces redistribution. The decrease in “a comprehensive” exceeded the increase in “a structured” by about 1.918 percentage points. With the prefix and control held fixed, the remaining endings must increase by 13.41% in aggregate. The joint edit increased “a step” by 95.2%, down from 256.6%, and the largest increase was 110.0% for “a lay”. The pooled gain in “a structured” was concentrated in just three of the 15 prompts, with wc_1405 accounting for 91.9% of the net gain. Suppression of “a comprehensive” held on all 15 prompts.

## Drift across the entire native test split

The table compares mean next-token KL in nats, evaluated on the same 733,440 histories for all three methods. Re-evaluating the saved previous weights on the full test split changes the reference numbers slightly from the earlier 1,920-history diagnostic. The primary statistic gives equal total weight to positions 3–5 and 6–50. Every position contributes.

| Pair | Previous | Output | Joint | Joint reduction | Joint reduction at positions 6–50 |
|---|---:|---:|---:|---:|---:|
| Tools | 4.287e−6 | 6.386e−7 | 6.549e−7 | 84.7% | 92.5% |
| Phones | 3.290e−6 | 2.942e−7 | 2.937e−7 | 91.1% | 88.5% |
| Stress | 7.481e−7 | 3.645e−10 | 3.646e−10 | 99.95% | 99.93% |
| Common | 0.003365 | 0.002994 | 0.002995 | 11.0% | 45.5% |

Both new methods reduced KL on all 15 prompts for each rare case. In the common case the joint edit reduced KL on 14 prompts. The exception was wc_1405, where KL increased from 0.0241 to 0.0301. The mean reduction across prompts was 0.000370 nats with a paired standard error of 0.0000204. The result also holds under uniform weighting of all 48 positions, with reductions of 90.8%, 88.7%, 99.93% and 16.3% respectively.

**The output rows alone captured nearly all of the gain.** At closely matched target rates, output-only edits had lower mean next-token total variation in all four cases. Joint refinement changed mean KL by less than 3% relative to the output-only fit in every case. For tools, output-only also reduced the largest neighboring change to 0.50% versus 1.80% for joint. For stress the joint MLP change had a relative matrix norm of only 1.5e−9. Tiny differences in that comparison can reflect FP32 rounding.

For these n-grams, the evidence favors starting with the output-only solve. The comparison to the previous run combines changes in editable weights, curvature, training context distribution, and iterative optimization. It cannot assign a separate share of the gain to each. The constrained optimizer can accept other event gradients, but restricting the output rows to the queried tokens exploits the structure of these particular events. The experiment does not establish the same gains for long sequences or abstract classifier events.

## Experimental design

Each pair was edited independently from the same frozen model. The study compares the previous constrained natural gradient to two new weight edits. Each used the same target training rates, the original rate of the common prefix and the original rate of a third, protected ending. None of the 21M-panel inputs or held-out history scores were used for fitting.

| Method | Editable parameters | Curvature and optimization |
|---|---|---|
| Previous | Final MLP down projection | 32 token draws per sampled context, four fixed directions with a nonlinear coefficient correction |
| Output | Separate output rows for the prefix and three endings | Full categorical Fisher in every editable coordinate, updated repeatedly against exact training rates |
| Joint | Output rows plus final MLP down projection | Start at Output, then jointly update the readout and internal weights with fresh gradients, curvature and nonlinear rate corrections |

The output edit unties the affected rows from the input embeddings. It changes the same output weights at every position in every prompt, without any matching rule at inference. The joint edit includes all 3,670,016 entries of the previous matrix and 4,096 additional readout parameters for each bigram pair, or 5,120 for the trigrams. The rest of the transformer is fixed. The four pairs are independent experiments.

### Which expectations are exact?

The fixed training distribution includes all 38,208 retained training trajectories across 15 prompts. It yields 4,271 distinct prompt and input-pair combinations. For the event rates, the common pair averages over all prompts, with equal prompt weight. The other pairs each use a single prompt, with 88 or 145 distinct inputs. Input-pair multiplicities are retained within prompts. For each pair, Qwen provides the probabilities of all factors of the target sequences, starting at response position 3.

The deterministic KL objective uses 15,609 contexts with a fixed weight for each. It includes every input pair at position 3, every continuation of those pairs with “a” at position 4, and every other observed three-token training history at position 4. For the tools prompt it also includes every input pair followed by “a purple” at position 5. The forced prefixes are weighted by the original model's probability of reaching them, while the other observed histories use empirical counts. The weights are normalized once. Every fit uses this same context distribution, with the full softmax over 248,320 tokens. The earlier run sampled positions 3–50. This change in context weighting matters when interpreting late-position KL.

### How the solver works

The [optimizer](../../../experiments/qwen_rate_edit/exact.py) minimizes mean KL from the original to the edited distribution plus squared weight penalties. For the readout, unchanged logits are grouped exactly. The Fisher for an individual context has blocks equal to the hidden-state outer product times the corresponding entry of the categorical covariance. For the MLP, the solver forms the full matrix gradient of the constrained objective, then computes the exact Fisher in the span of that new direction, the previous step and the full editable readout. It includes the cross terms between the two layers. This is a projected solve with an adaptive basis. It does not construct or invert the full transformer Fisher.

The output ridge for each row is 0.001 times its estimated largest initial block eigenvalue. The MLP ridge is 0.25, close to the previous value of 0.2514. The actual forward KL and four log-rate errors are recomputed during fitting. After the initial readout solve the joint stage runs eight iterations, followed by a nonlinear projection onto the four training rates. The common pair required backtracking and rate restoration during the solve because its full steps overshot. The training residual certifies feasibility up to numerical tolerance. It does not certify a global optimum.

### Evaluation

- The [replay](../../../experiments/qwen_rate_edit/run_exact.py) used the original 21M-panel selection, with the existing full-trajectory filter. The common replay contains 20,888,773 complete responses and 258,539 unique prompt and input-pair combinations. The tools and stress tests share 1,398,032 responses from wc_1852. Phones uses 1,399,613 responses from wc_0309. The rates are model probabilities averaged over recorded first-two-token inputs. The model was never asked to regenerate those inputs or complete new responses.
- For each case the neighboring events are the 1,000 highest-rate endings under the original model after excluding both targets and the protected ending. We evaluate the same 1,000 for all methods. The normalized total variation metric also compares the relative distribution of all 248,317 remaining endings after dividing out changes in their combined mass.
- The independent evaluation of next-token KL and total variation uses the entire native test split. Every one of 15,280 trajectories contributes its actual histories at positions 3–50. This gives 733,440 histories per edit. To reproduce the previous weighting, average positions 3–5 and 6–50 separately, give the two groups equal weight, then average the 15 prompts equally. The CSV also gives uniform-position results, the old 1,920-history probe and paired standard errors over trajectories within prompt. Each original trajectory stays intact when estimating uncertainty. This accounts for the variability of sampled test trajectories conditional on the prompts and trained weights.
- The [analysis](../../../experiments/qwen_rate_edit/exact_report.py) solves the unrestricted minimum-KL distribution given the joint edit's two achieved target rates and the original control and prefix rates. It uses five categories for each input. The two targets and named control are separate, with one category for other endings after the prefix and another for all outcomes outside it. The ratio between optimal and original probability is constant within each category for a given input. The smallest and largest ratios for other endings bound their marginal rate factors. The event-distribution KL has a different denominator and context weighting from the next-token drift diagnostic.

## Files and replay

Each [tools](tools/result.json), [phones](phones/result.json), [stress](stress/result.json) and [common](common/result.json) folder contains a verified weight bundle, full training history, four rates per prompt, tensor hashes, and a measures file. In each measures file the marginal order is original, output, joint. The smaller diagnostic uses output, joint. In `all_histories.npz` the dimensions of `drift` are trajectory, position, case, method and metric. Cases follow the order above, methods are previous, output, joint, and metrics are KL in nats and total variation. The counts array gives trajectory counts in prompt order.

For a fresh, pinned Qwen3.5-0.8B text tower at revision `2fc06364715b967f1860aea9cf38778875588b17`, in evaluation mode, use one case at a time. The tower weights are BF16 except for the final down projection. Rebuild the output matrix separately to keep the input embeddings fixed.

```python
import hashlib
import json
import torch
from safetensors.torch import load_file

@torch.no_grad()
def install(lm, folder, joint=True):
    meta = json.loads((folder / "result.json").read_text())
    patch = load_file(folder / "edited.safetensors")
    def digest(t):
        return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
    assert {k: digest(v) for k, v in patch.items()} == meta["hashes"]
    layer = lm.layers[-1].mlp.down_proj
    assert digest(layer.weight.float()) == meta["original_sha256"]
    w = patch["model.language_model.layers.23.mlp.down_proj.weight"] if joint else layer.weight.float()
    layer.weight = torch.nn.Parameter(w.to(layer.weight.device), requires_grad=False)
    layer.register_forward_pre_hook(lambda _, args: (args[0].float(),))
    output = lm.embed_tokens.weight.float().clone()
    key = "lm_head.delta_rows" if joint else "output_only.delta_rows"
    output[patch["lm_head.row_indices"].to(output.device)] += patch[key].to(output.device)
    return output

# With a fresh lm and the desired case's folder
output = install(lm, folder, joint=True)
logits = lm(input_ids, use_cache=False).last_hidden_state[:, -1].float() @ output.T
```

The [launcher](../../../experiments/qwen_rate_edit/launch_exact.py) uses a single paid GPU and can resume completed cases. The first run stopped when the common-pair constraint check detected overshoot. The retry preserved the two completed local bundles, replayed stress and finished the common case with smaller steps. Both jobs have stopped. The original checkpoint and earlier results are unchanged. The [tests](../../../experiments/qwen_rate_edit/test_exact.py) compare the grouped probabilities, gradients and Fisher blocks to direct differentiation and test finite feasibility on a small dense model. All eight numerical tests across both implementations passed. The largest absolute log-probability difference between cached scoring and the end-to-end check on six inputs per case was 0.000052 or less.
