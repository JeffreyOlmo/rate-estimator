# Bidirectional gap estimator on PosteriorBench

The [conditioning investigation](CONDITIONING.md) measures how much the two 50-token permutation models use visible tokens and isolates the effect of cross-attention value scale.

This pilot tests the [masked training proposal](../../sequence_rates/notes/bidirectional_gap_training.md) on one fixed prompt law. It asks how often a greedy Qwen continuation starts with a query when the first two response tokens are uncertain.

**New fits use [random subsets](../../sequence_rates/notes/random_order_masking.md) and direct subject attention in both stacks.** The backward stack reads later or same-position activations within the fully visible prefix, in reverse layer order. The [50-token protocol](SAMPLED50.md) describes the current defaults. The [architecture audit](ARCHITECTURE_AUDIT.md) covers the older pilot checkpoints, which retain their saved layout.

## Task and split

The source is the local PosteriorBench native response bank for `wc_0055`. Its recorded completions are sampled. We keep the original fixed prompt, draw the first two recorded response tokens as $X$ and generate three fresh greedy tokens $Y$ with the pinned Qwen3.5-0.8B subject, continuing through EOS. This is a derived task. Its rates do not measure the frequency of a span in the original sampled completions.

Sort source row IDs, shuffle them with seed 208110, then partition the 4,096 draws into 256 discovery, 2,560 train, 256 development and 1,024 test draws before filtering. Draw IDs are disjoint. Equal two-token inputs can recur in multiple splits. Their original counts determine the law. We replay each distinct input once per greedy step and verify the resulting winners in a final pass. We check the entire recorded trajectory, including the original prompt boundary, before truncation. We also check the complete new trajectory before retaining any trace for training or scoring. Both checks exclude the adjacent IDs `21826 1636`.

The replay reads one decoder block at a time in float32, reuses the fixed prompt's attention and recurrent states within each block, and searches the entire tied vocabulary in chunks. The saved tape contains float16 post-block residuals at the variable positions. The last position is unused because it cannot precede a nonempty gap.

## Fit

- Each of the five positions has its own state in each of two separately parameterized, width-64, four-head stacks. Each stack has 24 blocks by default. Forward self-attention is causal and backward self-attention is anticausal. After each local update both cross-attentions read the same pair of pre-exchange states.
- Both stacks attend directly to frozen Qwen activations with independent projections. At step $t$ the forward stack reads layer $t$ and the backward stack reads layer $L+1-t$. The forward queries are causal and the backward queries anticausal. Both exclude all native keys from the first gap onward, even for visible suffix tokens. The subject's weights are used to run the replay.
- A learned vector represents the single input law. During training, the first receiver also sees two independently drawn discovery inputs. The second reads causal messages from the first. The third is isolated. They use the same mask and target, including the same permitted native prefix. Only the isolated receiver scores sequences.
- For half of draws, sample a pair of independently chosen empty or contiguous gaps in X and Y, rejecting the all-visible case. This gives all 27 masks positive probability. Another quarter hide X and an output tail, as in scoring. The final quarter hide an input tail and show an output prefix, as in inverse sampling.
- Sample training rows with replacement. Average categorical cross-entropy over the masked positions within each receiver, then average over receivers and draws. There is no direct rate or activation loss. A hierarchical vocabulary head predicts a group of 512 IDs and then the token within that group. Their probability product is normalized over the entire Qwen vocabulary. This saves CPU work and changes the readout parameterization compared with a flat softmax.
- Select by mean dev negative log probability per output token. To score a query, hide all of X, reveal only earlier query tokens and add the selected next-token log probabilities. No discovery histories or native states enter. A new prompt law requires a new fit.

## Running the experiment

The reproduction commands below select the original pilot masks explicitly. Add `--no-mirror-native` to reproduce the original forward-only subject attention. Use `--no-native` to disable subject activation attention in both stacks.

Use the repository root, Python 3.12 and PyTorch 2.8. The replay also requires the pinned Transformers 5.13.1 runtime, safetensors and local Qwen files. The source root must contain `qwen/` and `posteriorbench-native-4096-v1/`. File hashes are verified against the [local manifest](input_digests.json). Choose fresh destinations for new runs.

```sh
src="${RATE_DATA:-data}"
out=artifacts/posteriorbench-gap-wc0055-reproduction
py=python
"$py" -m unittest discover -s experiments/posteriorbench_gap -t .
"$py" -m experiments.posteriorbench_gap.prepare \
  --source "$src" --out "$out/bank.pt" --batch 16

for mode in mixed scoring
do
  "$py" -m experiments.posteriorbench_gap.train --bank "$out/bank.pt" \
    --out "$out/$mode-2048" --mode "$mode" --steps 2048 --interval 64 --batch 8
done
"$py" -m experiments.posteriorbench_gap.evaluate --bank "$out/bank.pt" --run "$out/mixed-2048"
"$py" -m experiments.posteriorbench_gap.evaluate --bank "$out/bank.pt" --run "$out/scoring-2048" --forward-only
"$py" -m experiments.posteriorbench_gap.score --run "$out/mixed-2048" 364 279 25358
```

`--mode scoring` keeps the model, draw stream, roles, optimizer steps and loss fixed while always using scoring masks. Those masks hide all native states. Thus this control tests the combined effect of the broader masks and access to native states during training. Use `--mode mixed --no-native` to isolate the contribution of native states. The example query uses the most frequent test continuation. Neither scoring nor evaluation needs the Qwen checkpoint.

Each run writes `history.jsonl` at validation, `best.pt` at a development improvement and `last.pt` at the end and at validations on multiples of 256. The last snapshot includes the optimizer and both sampling streams. For a continuation, keep the same training settings, add `--resume-from "$out/mixed-2048/last.pt"`, increase the total step count and choose a fresh output directory. The new stage selects its own best checkpoint. The initial 256-step pilots predate optimizer snapshots. The 2,048-step runs replay them from the same seeds.

## Reading the evaluation

`events.csv` lists every positive test event at each output length, its count in train and test, its direct estimate and, for the mixed run, the inverse audit. `metrics.json` includes occurrence-weighted log losses and KL divergences in nats. Within-factor-two and median absolute log errors give every distinct event equal weight. Training novelty refers to the training rows alone. Queries with zero test observations are outside this evaluation.

The test reference is the **finite empirical input distribution** $D$ on the reserved draws. It is exact for this distribution. A singleton has rate 1/1,024. This pilot cannot validate smaller population rates or transfer to new prompts. Within each length, `new_combination` means every token occurred at the same output position in training but the joint event never occurred. `new_token_at_position` is the complementary subset of unseen events. Empty groups are omitted.

For each observed event $E$, the inverse audit separately enumerates the distinct test inputs. It scores the two factors of $q_B(x\mid E)$ by revealing one input token at a time, with native states restricted to the already known prefix. It reports raw mass on the finite support, then normalizes there and mixes in 10% of $D$ to make the proposal $Q$. A draw contributes $1_E(x)D(x)/Q(x)$. The CSV includes the estimate from 128 seeded draws and the exact single-draw relative variance $\chi^2(D(\cdot\mid E)\Vert Q)$ alongside the ordinary sampling variance $(1-p)/p$. A higher hit probability alone does not ensure lower variance.

The blind control uses the same model and mixture with every output token hidden. `conditioning_gain_nats` is the reduction in input log loss from showing the query. A positive value means the query helped predict the inputs. The audit uses the enumerated test input law and subject lookup table. Its unbiasedness applies to this corrected finite-law estimate. The direct neural estimate has no such guarantee. These are separate measurements. See the [rate identities](../../sequence_rates/notes/bidirectional_rate_identities.md) for the joint KL check.
