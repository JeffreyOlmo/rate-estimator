# Interpreter experiments

Start with the [results](INTERIM.md), [design](DESIGN.md) and [execution guide](RUNBOOK.md). The [job matrix](matrix.json) stores individual settings and resource choices. The supplementary JSON files extend those comparisons. The [online results](ONLINE_RESULTS.md) separate raw weight access from message passing along supplied connections.

For local CPU checks, run `python -m unittest discover -s experiments/interpreter_study -t .` from the checkout root. Use the test and Qwen extras in the [installation guide](../../README.md#tests).

Cloud reproduction requires Modal, an existing volume named by `RATE_VOLUME`, and prepared data at the locations in [real_data.py](real_data.py) or [qdata.py](qdata.py). The prepared GELU checkpoints, prompt banks and Pile shards are external research inputs. For the ARC image, check out the [pinned ARC dependency](https://github.com/alignment-research-center/low-probability-estimation/tree/acad4a70523032eeb85439b5a22e921eaab1cceb) at `third_party/arc_lpe`. The Qwen worker uses the separately pinned public assets under `RATE_DATA`.

- [Exact finite reference](BENCHMARK.md) and [definitions of the rates](ESTIMANDS.md)
- [Activation and mask comparisons](DEPENDENCE.md) and [loss bounds](LOSS_AND_RATES.md)
- [Controlled subjects](LAB.md), [connectivity tests](MECHANISM_CHECKS.md) and [output-column edits](WEIGHT_EDITS.md)
- [Prompt transfer](TRANSFER.md), [alignment](ALIGNMENT.md) and [capacity](CAPACITY.md)
- [Cost](COST.md), [forecasts](FORECAST.md) and [protocol amendments](AMENDMENTS.md)
