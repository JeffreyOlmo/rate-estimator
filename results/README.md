# Experiment snapshots

These folders contain selected metrics, configuration records and figures. Running the experiment code creates separate working files under `artifacts/`. References to local model tensors and raw arrays in the reports describe generated outputs.

| Question | Data |
| --- | --- |
| How do widths and training budgets compare? | [Qwen mirror settings and validation histories](mirror) |
| Does a moving subject benefit from posterior-guided updates? | [GELU training histories](gelu) |
| Does transfer depend on supplying the subject graph? | [Study report](../experiments/interpreter_study/INTERIM.md), [tables](interpreter_study/tables) and [plots](interpreter_study/figures) |
| How far do edits move nearby completions? | [Initial edit](../experiments/qwen_rate_edit/README.md), [natural gradient](qwen-rate-edit-20261215/natural/README.md) and [deterministic optimization](qwen-rate-edit-20261215/exact/README.md) |
| Do classifier forecasts survive fresh generation? | [Independent evaluation](pb-classifier-edit-20261215/README.md) |

Each training history is a snapshot through its last recorded step. A configured step budget alone does not imply completion. All release estimates use the population specified in the relevant report.
