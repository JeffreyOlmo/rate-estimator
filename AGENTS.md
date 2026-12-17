# Rate estimation

Use the checkpoint grid and Qwen prefix/math guides linked from README.md. Keep the byte subject, fixed-head stochastic experiment, pretrained greedy law, and math task separate. Reproduce earlier experiments with the saved configuration, split and precision. Preserve outputs and historical checkpoint import paths. Keep raw banks, private paths, model files, credentials and caches out of Git.

Use sequence_rates/README.md for ARC work. Preserve original law lengths, count-weighted conditional vocabulary CE, three receiver roles, whole-trajectory adjacent-pair filtering across every split before counts or traces, isolated law-only scoring and evaluation-only marker rates. Keep the original Modal launcher and independent random-MLP track intact in the research workspace.

Run python -m pytest -q and rate-estimator bounds. Only explicit Modal commands should launch GPU jobs.
