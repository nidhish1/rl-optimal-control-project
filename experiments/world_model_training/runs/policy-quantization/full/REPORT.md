# Quantization of the trained corrected movement policies

This stage runs after the completed training and flight-evaluation study.

## Which network was quantized?

The movement policy reads the drone observation and directly chooses four movement commands. It is the network produced by the corrected training experiment. The prediction network and critic were not quantized in this stage. The selected floating-point policy was retained beside its INT8 copy.

The target training variant was fixed in advance as `conditional`, the future-reward calculation correction. One policy for every training seed was selected using the study's already frozen development-course rule. No final-course score chose a variant, seed, or saved checkpoint.

## What happened in order?

1. Verified completed training, frozen development selection, and the completed confirmation records.
2. Copied each selected floating-point policy and converted its Linear layers to CPU INT8.
3. Saved and reloaded every INT8 file and verified its outputs and observation normalization.
4. Timed fixed model inputs, then flew each policy in both precisions on the same new courses.
5. Wrote the measured results below and retained the original checkpoints.

## Which saved policies were used?

| Training seed | Selected training update | Source policy |
|---:|---:|---|
| 0 | 1000 | `/home/kc5511/DreamNav_Run/runs/bptt-consistency/full/conditional/seed0/ckpt-i001000/policy.pt` |
| 1 | 250 | `/home/kc5511/DreamNav_Run/runs/bptt-consistency/full/conditional/seed1/ckpt-i000250/policy.pt` |
| 2 | 250 | `/home/kc5511/DreamNav_Run/runs/bptt-consistency/full/conditional/seed2/ckpt-i000250/policy.pt` |

## Storage and fixed-input timing

| Seed | FP32 file bytes | INT8 file bytes | Size reduction |
|---:|---:|---:|---:|
| 0 | 316,991 | 83,775 | 73.57% |
| 1 | 316,991 | 83,775 | 73.57% |
| 2 | 316,991 | 83,775 | 73.57% |

| Seed | Input batch | FP32 median ms | INT8 median ms |
|---:|---:|---:|---:|
| 0 | 1 | 0.03938 | 0.09156 |
| 0 | 128 | 0.25583 | 0.26279 |
| 1 | 1 | 0.03967 | 0.09248 |
| 1 | 128 | 0.25212 | 0.24908 |
| 2 | 1 | 0.03925 | 0.09166 |
| 2 | 128 | 0.25445 | 0.25772 |

Timing uses fixed synthetic normalized inputs, 25 warmups, and alternating precision order. Batch one matches a single policy decision. Batch 128 is an additional measurement, not the deployment setting. Action differences on these inputs do not measure navigation accuracy.

## Complete simulated flights

Each of 3 trained policies flew 50 courses in each precision. Every flight used the same map-assisted controller and a limit of 600 decisions. Both precisions received the same route guidance and true position. Their actions and trajectories can differ because of rounding.

| Precision | Successful flights | Collisions | Timeouts | Mean decision ms |
|---|---:|---:|---:|---:|
| FP32 | 60/150 | 30/150 | 60/150 | 0.4996 |
| INT8 | 57/150 | 34/150 | 59/150 | 0.5926 |

Mean of each seed/course flight's mean controller decision time; includes route-target update and action choice, excludes physics stepping. Equal weight per seed/course. Models may visit different states after rounding.

The measured success-rate difference, INT8 minus FP32, was -2.00 percentage points. Its 95% course-resampling interval was [-8.00, +3.33] percentage points. Training seeds are averaged within courses before resampling. This does not account for every possible training seed, and a zero-width interval from uniformly failed flights is not evidence that the models are equivalent.

## What these measurements support

The tables establish the measured storage, timing, and navigation outcomes for these policies, courses, and CPU. Smaller files alone do not establish faster decisions or unchanged navigation. No acceptance threshold for navigation loss was declared, so the report does not automatically label the quantized policies acceptable or claim general equivalence.

## Files

- `spec.json`: fixed study identity, selected checkpoints, courses, settings, and runtime.
- `policies/seedN/fp32/policy.pt`: unmodified floating-point policy copy.
- `policies/seedN/int8/policy.pt`: converted CPU movement policy; load with the normal policy loader.
- `episodes.csv`: one record per seed, precision, and course.
- `trajectories.npz`: actual simulated paths, linked by the CSV trajectory key.
- `results.json`: exports, timings, paired outcomes, and runtime measurements.
