# Training and inference cost

The question about pretraining length has at least three different denominators. A step can contain many subject examples. A masked trajectory may provide more than one supervised position. Arithmetic counts vary substantially with the vocabulary head and the use of a native replay. [Updates added by each fit](../../results/interpreter_study/tables/increments.csv) count continuations once. [Full trajectories](../../results/interpreter_study/tables/arithmetic.csv) include the work inherited at the start of a continuation. Recorded training time includes validation and checkpoint overhead to varying degrees. None of the figures is a billing estimate.

## Measured joint training on small subjects

Every subject was trained on all 16 contexts each update, with a fresh categorical draw per context. The interpreter received two sampled contexts per training subject at that instant, supervised with the exact next-token distribution. Its 128 examples per step came from the 64 training subjects. The pretraining implementation updates 128 subjects concurrently, including the development and held-out models. The following compares 2,048 coupled and standalone updates in cohort A on a study accelerator. It includes validation and storing checkpoints on the joint side. Independent replay checks that the subjects follow the same learning path. Only the linked runs establish the comparison across evidence conditions.

| Interpreter | Pretraining alone | Joint run | Ratio |
|---|---:|---:|---:|
| Native activations | 1.91 s | 17.21 s | 9.02× |
| Raw weights | 2.54 s | 20.80 s | 8.19× |
| Both | 2.27 s | 24.39 s | 10.75× |
| Learned edge functions | 1.94 s | 5.45 s | 2.81× |

Separate steady-state iterations after warmup took 1.10 ms for 128 subjects, 8.94 ms for the local weight reader, 9.68 ms for the direct reader, 1.89 ms for the learned edge functions, and 1.81 ms for the wired model. The interpreter iterations here replay the saved trajectory. The baseline measured 1.09 ms for a single subject. These tiny models are limited by dispatch and the amount of parallel work. Extrapolating seconds from this experiment to a billion-parameter model would be unjustified.

[Joint timing and replay checks](../../results/interpreter_study/tables/simultaneous.csv) · [Per-iteration samples](../../results/interpreter_study/tables/step_time.csv)
