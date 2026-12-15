# Bidirectional rate estimation

Use the [shared mirror](experiments/posteriorbench_gap/mirror.py) as the main training recipe and [EDITING.md](EDITING.md) for intervention protocols. Use the saved configuration for any historical checkpoint. Keep the masked objective, split identity, safe-prefix activation rule, three training roles and isolated scoring separate from controls that receive additional information.

For the ARC reference retain the original eight law lengths, count-weighted vocabulary cross-entropy and 32 greedy steps through EOS. Exclude the adjacent trigger across each entire native path in every split before constructing tables or exposing traces. Keep marker rates for evaluation only. Preserve existing outputs and checkpoint import paths.

Use the local test commands in README.md. Keep model files, patches, raw banks, credentials and per-run caches out of Git. Separate the results of small controlled subjects, Qwen, and native ARC experiments.
