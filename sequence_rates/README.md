# ARC sequence-prefix reference

The separate ARC benchmark uses a width-64, two-group marker estimator. Keep the eight original law lengths and generate 32 greedy steps through EOS. [Exclude the adjacent pair](marker/holdout.py) `21826, 1636` anywhere in every native trajectory, including the prompt boundary, before building counts or exposing traces in discovery, counting and evaluation.

Train the visible, peer-only and isolated receivers by count-weighted conditional vocabulary cross-entropy. Score a sequence from the law alone with the isolated receiver. Reserve the [exact marker rates](marker/verification.json) for evaluation. [Marker construction](marker/subject.py) uses the original ARC LPE dependency.

The original research workspace keeps the Modal entry point `arc_prism_sequence_rates_modal.py::launch` and the native assets. This checkout includes the reference checks and compatibility modules. The [checkpoint grid](../experiments/checkpoint_grid/README.md) and [math pipeline](../experiments/qwen_prefix_math/README.md) are separate experiments.
