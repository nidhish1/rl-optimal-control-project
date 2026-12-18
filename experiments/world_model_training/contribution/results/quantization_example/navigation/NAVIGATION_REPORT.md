# FP32 versus INT8 navigation pilot

This is a navigation pilot, not the final demonstration that quantization preserves mission quality.

The two models flew the same 5 challenge courses. FP32 completed 3/5; INT8 completed 5/5. The mean decision latency was 38.163 ms for FP32 and 35.288 ms for INT8. The FP32/INT8 latency ratio was 1.081; a value above 1 means INT8 took less time. The measured latency reduction was 7.53% (a negative value means slower).

## What was held constant

The simulator, courses, route guidance, planning settings and collision calibration were identical. The INT8 source hash matches the FP32 checkpoint. Each flight starts with a new controller and a planner random seed equal to its course ID. Execution order alternates between models on successive courses. The controller receives the map route and true position, as the existing route-subgoal baseline does.

The planner uses a 10-step prediction horizon, 128 candidate action sequences, 16 elites and 4 search iterations. Both models run on CPU with one PyTorch compute thread. Each flight is limited to 600 navigation steps. No training occurs.

## Measurements

| Measurement | FP32 | INT8 |
|---|---:|---:|
| Completed missions | 3/5 | 5/5 |
| Flights ending in collision | 2/5 | 0/5 |
| Flights reaching the time limit | 0/5 | 0/5 |
| Mean waypoints reached, out of 3 | 2.200 | 3.000 |
| Mean decision latency, ms | 38.163 | 35.288 |
| Mean fraction of decisions over 100 ms | 0.006 | 0.003 |
| Number of decisions measured | 500 | 615 |

INT8 gained success on 2 courses and lost success on 0 courses. It added collisions on 0 courses and removed collisions on 2 courses. The mean paired latency change, INT8 minus FP32, was -2.875 ms.

Time around route context update and controller.act in run_episode; excludes simulator stepping, recurrent-state update after the action, checkpoint loading and environment construction. Each course receives equal weight.

The flights can take different actions after quantization, so the models may visit different states and make different numbers of decisions. These timings measure the controller during each model's own flights. Use the separate fixed-input inference benchmark to compare model computation on identical inputs.

## Each matched course

| Course | FP32 result | INT8 result | FP32 mean ms | INT8 mean ms | FP32/INT8 |
|---|---|---|---:|---:|---:|
| 1431000 | success | success | 34.631 | 35.522 | 0.975 |
| 1431001 | success | success | 36.113 | 32.106 | 1.125 |
| 1431002 | success | success | 37.567 | 36.265 | 1.036 |
| 1431003 | collision | success | 44.079 | 39.163 | 1.126 |
| 1431004 | collision | success | 38.427 | 33.385 | 1.151 |

## What the result does and does not establish

This is a validation pilot on one pair of checkpoints. It does not establish unchanged navigation quality or performance on other CPUs. No confidence interval or significance claim is computed.

The collision probability calibration was kept fixed to isolate the effect of quantization. Matching the calibration numbers does not guarantee that quantized predictions remain equally calibrated. A larger comparison on new courses is needed before claiming preserved navigation quality. The reserved BPTT final courses were not used.

## Files

- `spec.json` records checkpoint hashes, code hashes, settings, course IDs and runtime before the flights.
- `episodes.csv` contains one row per completed flight and is flushed after every flight.
- `trajectories.npz` contains position sequences; each CSV row names its trajectory key.
- `navigation_results.json` contains complete paired measurements and the definitions used here.
