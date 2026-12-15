# Sequence rates

## ARC sequence-prefix estimator

The width-64 two-group marker run is the greedy comparison for new [bidirectional experiments](../experiments/interpreter_study/dual.py). The original research workspace retains its launcher and checkpoint paths. This distribution includes the [corpus checks](../experiments/interpreter_study/real_data.py), [model and mask definitions](../experiments/interpreter_study/dual.py), [training loop](../experiments/interpreter_study/gelu.py), [evaluation](../experiments/interpreter_study/evaluation.py), and [marker construction](marker/subject.py).

Keep all eight original ARC prompt lengths and 32 greedy steps continuing through EOS. Screen the adjacent IDs `21826, 1636` across each complete native trajectory in every split, including the prompt–continuation boundary, before building counts or exposing activations. Repeated prefixes keep occurrence weight in the conditional vocabulary cross-entropy. Train with the visible, peer-only and isolated receivers. Only the isolated receiver scores sequences. The [marker verification record](marker/verification.json) is reserved for evaluation. The positive rate concerns the original prompt law. No positive marker examples remain in the filtered data.

## Theory

- [Bidirectional estimation and ARC](notes/bidirectional_arc.md) connects masked consistency to a joint distribution, bounds rate and gradient errors against the subject, and characterizes the cost of changing rates at fixed inputs. [Exact finite checks](notes/check_bidirectional_arc.py)
- [Two-stack architecture and scoring](notes/bidirectional_gap_training.md)
- [Random-order likelihood identity](notes/random_order_masking.md)
- [Output and input posterior identities](notes/bidirectional_rate_identities.md)
- [Information retained by the estimator](notes/bidirectional_capacity.md)
- [Mask allocation](notes/optimal_masking.md) and [sampler](notes/mask_design.py)
- [Combining direct forecasts and inverse proposals](notes/bidirectional_math.md) and [finite checks](notes/check_bidirectional_math.py)
- [Gradients for subject editing](notes/bidirectional_rate_gradients.md)

The contiguous-gap calculations describe a restricted mask family. The main procedure samples a uniform hidden count and then a uniform subset over the complete execution.
