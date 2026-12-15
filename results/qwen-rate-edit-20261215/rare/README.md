# Rare n-gram edits on two PosteriorBench prompts

December 15, 2026 · Exploratory follow-up to the [common bigram edit](../../../experiments/qwen_rate_edit/README.md)

Three independent single-step edits start from the same Qwen3.5-0.8B weights. The mirror at step 20,480 supplied 1,024 prompt-pair proposals per target. Within each prompt, the prior is the frequency of the first two response tokens on its training split. A 15% prior mixture protects support. The two self-normalized gradients determine a minimum-norm update of the final MLP down projection targeting log-rate changes of +0.6 and −0.6. Each saved safetensors file replaces that matrix in a separate copy of Qwen. Do not combine them.

The four bigrams were chosen after inspecting the archived counts. The trigrams were constructed as a stress test. All six targets had zero occurrences at the scored position in the corresponding prompt's training split. The two prompt slices cover 2,797,645 distinct retained rows from the 21M panel. The tools and stress cases share one slice. Qwen supplies the teacher-forced probability starting at token three for each recorded input pair. Multiplicities are preserved. These rates are exact averages for that input sample and numerical model. They do not estimate how the edit changes the distribution of the first two tokens or the probability of reaching token 50.

| Edit | Event | Archive hits | Before | After | Factor on all pairs | Factor on pairs unseen in training |
|---|---|---:|---:|---:|---:|---:|
| Tools (`tools.safetensors` generated locally) · wc_1852 | a guide | 13 | 1.135e−5 | 2.060e−5 | 1.816 | 1.256 |
| Tools | a fascinating | 14 | 1.082e−5 | 7.167e−6 | 0.662 | 0.742 |
| Phones (`phones.safetensors` generated locally) · wc_0309 | a first | 3 | 4.183e−7 | 6.933e−7 | 1.657 | 1.512 |
| Phones | a recent | 4 | 4.129e−6 | 2.478e−6 | 0.600 | 0.688 |
| Stress (`stress.safetensors` generated locally) · wc_1852 | a purple violin | Unavailable | 4.581e−15 | 7.020e−15 | 1.532 | 1.240 |
| Stress | a purple submarine | Unavailable | 1.138e−14 | 9.498e−15 | 0.834 | 0.732 |

The stress case shifted the shared prefix “a purple” by +26.2% and the control “a purple galaxy” by +19.7%. Given that prefix, the relative changes in the two aggregate conditional probabilities were +21.4% and −33.9%. For “a purple submarine” the change reversed sign on seen pairs (+10.0%). Unseen pairs accounted for 72.1% of the original held-out event mass.

The learned proposal reduced the variance of the importance-weighted **rate** estimate for “a guide” by a factor of 172 relative to sampling pairs from the prior and teacher-forcing the same query. It increased variance for the other five by factors of 2.0 to 6.7. This comparison uses the exact training support and concerns rate variance, not gradient variance. The effective sample size for “a purple submarine” was 1.03 out of 1,024. This experiment demonstrates local control on selected events without establishing an advantage over gradients estimated from ordinary prompt sampling.

The worker timed 46.5 seconds inside the experiment. The [CSV](rates.csv) includes shared-prefix and control rates, gradient diagnostics and log-ratio standard errors for variation in sampled input pairs. [Raw diagnostics](result.json) · [Scoring code](../../../experiments/qwen_rate_edit/rare.py) · [Local verification](../../../experiments/qwen_rate_edit/rare_report.py)
