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
