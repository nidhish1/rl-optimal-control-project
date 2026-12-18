# Movement-policy training comparison

**The saved results include completed training and confirmation flights on courses held out from checkpoint selection.**

**None of the final policies completed a confirmation flight successfully.** Saving a checkpoint does not by itself produce a useful navigation policy.

## What this experiment does

The movement policy is the network that chooses the drone's next movement. The prediction network estimates what will happen after a proposed movement. These experiments reuse the prediction network while training four versions of the movement policy.

The original version provides the comparison. The future-reward correction changes how the trainer values later rewards when a flight may already have ended. The training-weight correction reduces the influence of imagined states the drone is unlikely to reach. The fourth version applies both changes. These are changes to policy training; this report contains no model-quantization experiment.

## What has actually run

The results record **12 completed training runs**. A seed is the number used to repeat a particular random training setup; different seeds test how much training outcomes vary.

| Training setting | Seed | Training updates | Starting states per update | Imagined steps per state |
| --- | ---: | ---: | ---: | ---: |
| Original training rule | 0 | 18000 | 1024 | 16 |
| Original training rule | 1 | 18000 | 1024 | 16 |
| Original training rule | 2 | 18000 | 1024 | 16 |
| Future-reward correction | 0 | 18000 | 1024 | 16 |
| Future-reward correction | 1 | 18000 | 1024 | 16 |
| Future-reward correction | 2 | 18000 | 1024 | 16 |
| Training-weight change | 0 | 18000 | 1024 | 16 |
| Training-weight change | 1 | 18000 | 1024 | 16 |
| Training-weight change | 2 | 18000 | 1024 | 16 |
| Both changes | 0 | 18000 | 1024 | 16 |
| Both changes | 1 | 18000 | 1024 | 16 |
| Both changes | 2 | 18000 | 1024 | 16 |

A training update changes the policy's learned numbers. The imagined steps are predictions used for training, not successful simulator flights.

**Development evaluation:** 50 courses per policy (course IDs 1430000–1430049), with at most 600 simulator steps per flight.

**Confirmation evaluation:** 150 courses per policy (course IDs 1440000–1440149), with at most 600 simulator steps per flight.

## Navigation results

A success means the drone completed the navigation task. A collision means it hit an obstacle. A timeout means it reached the step limit before finishing. Mean goal progress measures how far it advanced toward the goal on a scale from 0 to 1; progress alone is not a completed mission.

The following counts combine the recorded training seeds for each setting. Each saved policy is evaluated on the same course set, so these totals include repeated courses. The selected and final rows may also evaluate identical policy weights; they are not independent experiments.

| Policy version | Training setting | Seeds | Successes / flights | Collisions / flights | Timeouts / flights | Mean goal progress |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Final | Original training rule | 3 | 0 / 450 (0.0%) | 172 / 450 (38.2%) | 278 / 450 (61.8%) | 0.140 |
| Final | Future-reward correction | 3 | 0 / 450 (0.0%) | 219 / 450 (48.7%) | 231 / 450 (51.3%) | 0.210 |
| Final | Training-weight change | 3 | 0 / 450 (0.0%) | 190 / 450 (42.2%) | 260 / 450 (57.8%) | 0.138 |
| Final | Both changes | 3 | 0 / 450 (0.0%) | 187 / 450 (41.6%) | 263 / 450 (58.4%) | 0.198 |
| Selected | Original training rule | 3 | 326 / 450 (72.4%) | 34 / 450 (7.6%) | 90 / 450 (20.0%) | 0.859 |
| Selected | Future-reward correction | 3 | 177 / 450 (39.3%) | 85 / 450 (18.9%) | 188 / 450 (41.8%) | 0.652 |
| Selected | Training-weight change | 3 | 312 / 450 (69.3%) | 59 / 450 (13.1%) | 79 / 450 (17.6%) | 0.828 |
| Selected | Both changes | 3 | 107 / 450 (23.8%) | 132 / 450 (29.3%) | 211 / 450 (46.9%) | 0.548 |

## How certain is the comparison?

Each difference compares a changed training rule with the original rule on matching courses. A difference of +10 percentage points means ten more successes per hundred flights. The program averages training seeds within each course, then repeatedly resamples courses to estimate the 95% interval. This interval describes uncertainty across courses; it does not capture all variation across possible training seeds.

| Policy version | Change versus original | Difference (percentage points) | 95% course interval | Courses | Interpretation |
| --- | --- | ---: | --- | ---: | --- |
| Final | Future-reward correction | +0.0 | [+0.0, +0.0] | 150 | The interval includes zero; it does not establish a difference. |
| Final | Training-weight change | +0.0 | [+0.0, +0.0] | 150 | The interval includes zero; it does not establish a difference. |
| Final | Both changes | +0.0 | [+0.0, +0.0] | 150 | The interval includes zero; it does not establish a difference. |
| Selected | Future-reward correction | -33.1 | [-38.9, -27.3] | 150 | Lower success on the evaluated courses; the interval excludes zero. |
| Selected | Training-weight change | -3.1 | [-8.0, +1.8] | 150 | The interval includes zero; it does not establish a difference. |
| Selected | Both changes | -48.7 | [-54.0, -43.3] | 150 | Lower success on the evaluated courses; the interval excludes zero. |

An interval of [0, 0] from identical outcomes on a small course set does not prove the methods are equivalent. The raw JSON also records the interaction comparison between the two corrections.

## Which saved policy is being evaluated?

A checkpoint is a saved copy of a network's learned numbers. The **final** checkpoint is the policy at the last scheduled training update. The **selected** checkpoint is the earlier-or-final policy with the highest mean goal progress on the development courses. Ties use the smaller update count and then the checkpoint name. Selection is frozen before confirmation flights, so confirmation outcomes do not choose the winner.

| Training run | Selected checkpoint | Selected update | Final checkpoint | Final update | Same policy weights? |
| --- | --- | ---: | --- | ---: | --- |
| legacy/seed0 | [legacy/seed0/ckpt-i001000](<legacy/seed0/ckpt-i001000/policy.pt>) | 1000 | [legacy/seed0/ckpt-final](<legacy/seed0/ckpt-final/policy.pt>) | 18000 | No |
| legacy/seed1 | [legacy/seed1/ckpt-i001000](<legacy/seed1/ckpt-i001000/policy.pt>) | 1000 | [legacy/seed1/ckpt-final](<legacy/seed1/ckpt-final/policy.pt>) | 18000 | No |
| legacy/seed2 | [legacy/seed2/ckpt-i001000](<legacy/seed2/ckpt-i001000/policy.pt>) | 1000 | [legacy/seed2/ckpt-final](<legacy/seed2/ckpt-final/policy.pt>) | 18000 | No |
| conditional/seed0 | [conditional/seed0/ckpt-i001000](<conditional/seed0/ckpt-i001000/policy.pt>) | 1000 | [conditional/seed0/ckpt-final](<conditional/seed0/ckpt-final/policy.pt>) | 18000 | No |
| conditional/seed1 | [conditional/seed1/ckpt-i000250](<conditional/seed1/ckpt-i000250/policy.pt>) | 250 | [conditional/seed1/ckpt-final](<conditional/seed1/ckpt-final/policy.pt>) | 18000 | No |
| conditional/seed2 | [conditional/seed2/ckpt-i000250](<conditional/seed2/ckpt-i000250/policy.pt>) | 250 | [conditional/seed2/ckpt-final](<conditional/seed2/ckpt-final/policy.pt>) | 18000 | No |
| weighted/seed0 | [weighted/seed0/ckpt-i001000](<weighted/seed0/ckpt-i001000/policy.pt>) | 1000 | [weighted/seed0/ckpt-final](<weighted/seed0/ckpt-final/policy.pt>) | 18000 | No |
| weighted/seed1 | [weighted/seed1/ckpt-i000500](<weighted/seed1/ckpt-i000500/policy.pt>) | 500 | [weighted/seed1/ckpt-final](<weighted/seed1/ckpt-final/policy.pt>) | 18000 | No |
| weighted/seed2 | [weighted/seed2/ckpt-i001000](<weighted/seed2/ckpt-i001000/policy.pt>) | 1000 | [weighted/seed2/ckpt-final](<weighted/seed2/ckpt-final/policy.pt>) | 18000 | No |
| conditional_weighted/seed0 | [conditional_weighted/seed0/ckpt-i000500](<conditional_weighted/seed0/ckpt-i000500/policy.pt>) | 500 | [conditional_weighted/seed0/ckpt-final](<conditional_weighted/seed0/ckpt-final/policy.pt>) | 18000 | No |
| conditional_weighted/seed1 | [conditional_weighted/seed1/ckpt-i000250](<conditional_weighted/seed1/ckpt-i000250/policy.pt>) | 250 | [conditional_weighted/seed1/ckpt-final](<conditional_weighted/seed1/ckpt-final/policy.pt>) | 18000 | No |
| conditional_weighted/seed2 | [conditional_weighted/seed2/ckpt-i000500](<conditional_weighted/seed2/ckpt-i000500/policy.pt>) | 500 | [conditional_weighted/seed2/ckpt-final](<conditional_weighted/seed2/ckpt-final/policy.pt>) | 18000 | No |

## What these results do not demonstrate

- Progress toward the goal and successful mission completion are different measurements. A higher progress score does not establish a higher success rate.
- An elapsed-time curve alone does not establish a speed improvement at equal navigation quality. The success and collision results must support that comparison too.
- These are simulator measurements. They do not demonstrate performance on a physical drone.
- This training report does not measure quantization. The subsequent policy-quantization stage compares the selected corrected movement policies in floating-point (FP32) and 8-bit integer (INT8) form and writes its own REPORT.md.

## Files containing the evidence

- [results.json](<results.json>): All recorded measurements and comparisons.
- [development_curves.csv](<development_curves.csv>): Development measurements at each saved training update.
- [confirmation_table.csv](<confirmation_table.csv>): Confirmation measurements for each setting, seed, and saved policy.
- [development_curves.png](<development_curves.png>): Development progress, success, and collision curves.
- [frozen_study.json](<frozen_study.json>): Checkpoint choices and evaluation courses fixed before confirmation.
- [confirmation_results.json](<confirmation_results.json>): Completed confirmation evaluations and their saved-policy identities.
- [evaluation/development](<evaluation/development>): Development flight records.
- [evaluation/confirmation](<evaluation/confirmation>): Confirmation flight records.

This report is generated from the saved result files. It does not run training or evaluation. The study evaluator verifies the underlying records before producing its summary; regenerating this readable report alone does not repeat those checks.
