# Phrase-rate inference

Use the posttrained checkpoint and the deterministic estimator rollout in [Posttrain and predict phrase occurrence](README.md#posttrain-and-predict-phrase-occurrence). Qwen encodes the prompt once. The estimator feeds back its own softmax for 50 steps and reads the terminal phrase head. For a pretraining-only checkpoint, the CLI supports the older first-hit scan.
