# GELU teacher forcing

[The paired trainer](train.py) compares one-step teacher labels against autonomous greedy continuations at the same law and cut. The [data loader](data.py) screens the entire trajectory before constructing traces and preserves native prompt lengths and split identities. The run needs CUDA and the archived ARC law, checkpoint and trajectory directories named in that loader. These assets are external to this repository. Invoke `train.run(folder, steps, commit)` with a fresh output path and a storage commit callback on that worker.

For comparisons on finite stochastic prompt mixtures see the [interpreter study](../interpreter_study/INTERIM.md).
