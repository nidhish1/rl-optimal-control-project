# DreamNav quantization: completed implementation and initial results

**Historical prediction-network example.** This report quantized the existing GRU prediction network. The current ordered experiment trains movement policies first and then quantizes the selected corrected movement policies. Follow `START_HERE.md` for that workflow. Its final report is generated at `runs/policy-quantization/full/REPORT.md`; the measurements below are not results of that stage.

## What this work did

The supplied trained prediction network was converted to a CPU INT8 copy. The prediction network receives sensor readings and proposed movements, then predicts the next readings and collision probability. The navigation planner uses these predictions to choose movements. This work did not train a new movement policy.

**The converted file is 67.33% smaller. It was faster for a batch of 128 predictions and slower for a single prediction. In the five-course navigation comparison, the controller using INT8 completed five courses and the controller using the original network completed three.** These are measurements of this checkpoint, CPU, and course list. Five courses are an initial comparison, not evidence of general navigation superiority.

The measurements were performed on December 9, 2026 in the assistant's execution environment. They have not been run on the user's NYU account. The complete code and raw records are in the updated project package.

## The result in ordinary terms

| Measurement | Original floating point | Quantized INT8 | Interpretation |
|---|---:|---:|---|
| Comparable saved network file | 422,325 bytes | 137,973 bytes | 67.33% less storage |
| One prediction at a time, median model-call time | 0.1043 ms | 0.1618 ms | INT8 was slower for this small call |
| 128 predictions at once, median model-call time | 0.5020 ms | 0.4282 ms | INT8 used 14.7% less time for this batch |
| Completed courses in the navigation pilot | 3 of 5 | 5 of 5 | Exact observed outcomes; only five courses |
| Flights ending in collision | 2 of 5 | 0 of 5 | Exact observed outcomes |
| Mean controller decision time during those flights | 38.163 ms | 35.288 ms | INT8 used 7.53% less decision time on average |

A millisecond is one thousandth of a second. Model-call time measures the prediction network alone. Controller decision time includes the planning search and route-target update, but excludes physics simulation and the later recurrent-state update. The five courses receive equal weight when averaging decision times. The original and quantized controllers can take different actions and visit different states, so this flight timing is different from the fixed-input model-call benchmark.

## What was compared fairly

The original source is `runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`. It contains a trained GRU prediction network with 95,982 parameters. The conversion leaves the source file unchanged. The INT8 file records the original source file's SHA-256 identity, and the paired flight runner verifies that identity.

Both versions receive the same recorded observations and actions in the prediction comparison. This used 321 recorded validation flights containing 30,206 transitions, including 229 transitions with collisions. All these layouts were already used in the source checkpoint's validation. This replay must not be presented as an untouched final test.

Both versions use the same physics simulator, five challenge courses, planning settings, and collision calibration in the navigation comparison. The planner tests 128 proposed movement sequences, predicts ten steps ahead, retains 16 candidates per search iteration, and runs four search iterations. Each course starts a new controller with the same random seed for the two versions. Execution order alternates between versions across courses.

Both controllers receive nearby route targets from the known map and true position. The findings therefore apply to that shared map-assisted setting. The courses are 1431000 through 1431004. Each flight is allowed up to 600 movement decisions. The separate final course list for the policy-training correction was not used.

## Did rounding alter the predictions?

Yes. Quantization changes numerical precision, so we measured the change instead of assuming equality.

For the distance sensors, the root mean square prediction error was 0.341176 meters before conversion and 0.341542 meters after conversion. This is an aggregate error measure across the recorded next observations; it is not a promise about every prediction. Velocity prediction error also increased slightly, from 0.036480 to 0.037109 meters per second.

The mean absolute collision-probability change was 0.000495 on a probability scale from zero to one. The maximum change was 0.116959, or about 11.7 percentage points. Small average changes therefore do not establish identical risk predictions. The converted network's actual flight behavior must be measured separately, as in the included pilot.

## What files contain the contribution?

Within the updated project:

- `dreamnav/quantization.py` converts, safely saves and reloads, measures, and reports the trained network.
- `dreamnav/quantized_navigation.py` runs the matched complete flights and writes their report.
- `dreamnav/model.py` recognizes the explicit INT8 checkpoint format so the existing controller can load it.
- `contribution/results/quantization_example/world-int8.pt` is the completed converted prediction network.
- `contribution/results/quantization_example/results.json` contains the model measurements and recorded-flight identities.
- `contribution/results/quantization_example/navigation/episodes.csv` contains the ten individual flight records.
- `contribution/results/quantization_example/navigation/spec.json` contains the fixed settings and checkpoint identities.
- `contribution/results/quantization_example/navigation/trajectories.npz` contains the paths flown.

The two historical prediction-network reports follow below. Their measured inputs and settings are preserved under `contribution/results/quantization_example/`. The current `START_HERE.md` explains the later movement-policy experiment; it does not ask you to repeat this earlier prediction-network example.

## What conclusion can be used in the project report?

A supported statement is:

> CPU INT8 conversion reduced the saved prediction-network file by 67.33%. On the tested CPU, median inference time fell by 14.7% for a batch of 128 predictions and increased for a batch of one. In an initial five-course comparison with identical map-assisted planning settings, the original controller completed three courses and the INT8 controller completed five; average controller decision time fell by 7.53%. These pilot outcomes motivate a larger matched navigation evaluation but do not establish general superiority.

The separate training-correction experiment has not completed its long 12-run evaluation. Quantization of this already trained prediction network does not depend on that experiment, and these quantization measurements do not establish faster policy training.

---

# Detailed prediction-network measurements

# GRU world-model quantization results

## What was done

An existing trained GRU world model was copied and converted to dynamic INT8 for CPU inference. No model or policy was retrained. The original checkpoint was preserved. The GRU and all Linear layers use quantized weights. Observations, actions, normalization, hidden state, biases and outputs remain floating point.

Source: `runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`.

Source SHA-256: `47598535a89ccd91f2519a1cb62373a9aee2d7548aa2fca6b9b47dbbd235e2d1`.

Runtime: PyTorch 2.15.0+cpu; engine x86; 1 CPU thread(s); x86_64.

## File size

Both exports retain the same training/calibration metadata; the INT8 file also records its conversion. These are measured file sizes, including metadata and serialization overhead.

| File | Bytes |
|---|---:|
| Original trained checkpoint | 422,303 |
| FP32 inference export | 422,325 |
| INT8 inference export | 137,973 |

INT8 is 67.33% smaller than the FP32 export (3.06 times smaller).

## Prediction accuracy on recorded flights

The comparison used 321 validation episodes, 30,206 recorded transitions, and 229 collision transitions. The exact files and their hashes are recorded in results.json. Both models received the same recorded observations and actions. Each kept its own memory state, reset at goal changes and episode ends. The existing collision calibration was kept unchanged. 321 evaluated layouts were already listed in the source checkpoint's validation data; a replay of those layouts is not a fresh final test.

RMSE means root mean square error. A smaller value means predictions were closer to the recorded next observation.

| Measurement | FP32 | INT8 |
|---|---:|---:|
| Next LiDAR range RMSE, meters | 0.341176 | 0.341542 |
| Next velocity RMSE, meters/second | 0.036480 | 0.037109 |
| Collision probability squared error (Brier score) | 0.00405179 | 0.00404549 |

Mean absolute change in collision probability: 0.000495; 95th percentile: 0.001062; maximum: 0.116959. Probabilities run from 0 to 1. These measure prediction changes, not additional crashes.

## CPU model-step latency

CPU model: AMD EPYC 9V74 80-Core Processor. Timings were rerun after the simulator dependency build finished and before paired navigation runs.

Each timed call predicts one next observation. Batch 1 represents one observation; batch 128 represents a typical MPC candidate batch. Calls use the same fixed recorded inputs, zero initial memory, warmup calls and alternating measurement order. This does not include the full planner or simulator. Speedup above 1 means INT8 was faster; below 1 means it was slower.

| Batch | FP32 median, ms | INT8 median, ms | FP32 / INT8 |
|---:|---:|---:|---:|
| 1 | 0.1043 | 0.1618 | 0.645 |
| 128 | 0.5020 | 0.4282 | 1.172 |

## What this establishes

Conversion, safe reload, artifact size, one-step prediction changes and local CPU model-step latency have been measured. A smaller file does not imply a faster planner or safer flights. Navigation quality requires running FP32 and INT8 inside the same controller on the same courses with the same planner settings and seeds. Results from such paired flights must be reported separately.

## Output files

- `world-fp32.pt` is the unchanged floating-point model in a fresh checkpoint file.
- `world-int8.pt` is the CPU quantized model, loadable through `dreamnav.model.load_world_model`.
- `results.json` contains measurements, runtime details, module coverage and data hashes.
- `REPORT.md` is this explanation of the measurements.

The INT8 model is for inference. Keep the floating-point checkpoint for further gradient training. PyTorch's legacy eager quantization APIs are deprecated in newer releases; this report records the exact version used so the measured setup can be reproduced.

---

# Detailed complete-flight measurements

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
