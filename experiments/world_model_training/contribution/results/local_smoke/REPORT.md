# Movement-policy training comparison

**This is an integration test, not evidence that a training change improves navigation.**
It exercises training, saving policies, simulator evaluation, and result generation. Its short training runs and small course set cannot establish better performance or prevention of late training failure.

The small test's confirmation stage is complete. The `final_confirmation_complete` flag refers to this test's own course set. It does not mean the planned full experiment has been run.

The smoke-test record explicitly states that the reserved final research courses were not evaluated.

**None of the final policies completed a confirmation flight successfully.** Saving a checkpoint does not by itself produce a useful navigation policy.

## What this experiment does

The movement policy is the network that chooses the drone's next movement. The prediction network estimates what will happen after a proposed movement. These experiments reuse the prediction network while training four versions of the movement policy.

The original version provides the comparison. The future-reward correction changes how the trainer values later rewards when a flight may already have ended. The training-weight correction reduces the influence of imagined states the drone is unlikely to reach. The fourth version applies both changes. These are changes to policy training; this report contains no model-quantization experiment.

## What has actually run

The results record **4 completed training runs**. A seed is the number used to repeat a particular random training setup; different seeds test how much training outcomes vary.

| Training setting | Seed | Training updates | Starting states per update | Imagined steps per state |
| --- | ---: | ---: | ---: | ---: |
| Original training rule | 0 | 100 | 32 | 16 |
| Future-reward correction | 0 | 100 | 32 | 16 |
| Training-weight change | 0 | 100 | 32 | 16 |
| Both changes | 0 | 100 | 32 | 16 |

A training update changes the policy's learned numbers. The imagined steps are predictions used for training, not successful simulator flights.

**Development evaluation:** 2 courses per policy (course IDs 1430000, 1430001), with at most 600 simulator steps per flight.

**Confirmation evaluation:** 2 courses per policy (course IDs 1430010, 1430011), with at most 600 simulator steps per flight.

## Navigation results

A success means the drone completed the navigation task. A collision means it hit an obstacle. A timeout means it reached the step limit before finishing. Mean goal progress measures how far it advanced toward the goal on a scale from 0 to 1; progress alone is not a completed mission.

The following counts combine the recorded training seeds for each setting. Each saved policy is evaluated on the same course set, so these totals include repeated courses. The selected and final rows may also evaluate identical policy weights; they are not independent experiments.

| Policy version | Training setting | Seeds | Successes / flights | Collisions / flights | Timeouts / flights | Mean goal progress |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Final | Original training rule | 1 | 0 / 2 (0.0%) | 2 / 2 (100.0%) | 0 / 2 (0.0%) | 0.141 |
| Final | Future-reward correction | 1 | 0 / 2 (0.0%) | 2 / 2 (100.0%) | 0 / 2 (0.0%) | 0.174 |
| Final | Training-weight change | 1 | 0 / 2 (0.0%) | 2 / 2 (100.0%) | 0 / 2 (0.0%) | 0.183 |
| Final | Both changes | 1 | 0 / 2 (0.0%) | 2 / 2 (100.0%) | 0 / 2 (0.0%) | 0.382 |
| Selected | Original training rule | 1 | 0 / 2 (0.0%) | 2 / 2 (100.0%) | 0 / 2 (0.0%) | 0.141 |
| Selected | Future-reward correction | 1 | 0 / 2 (0.0%) | 2 / 2 (100.0%) | 0 / 2 (0.0%) | 0.174 |
| Selected | Training-weight change | 1 | 0 / 2 (0.0%) | 2 / 2 (100.0%) | 0 / 2 (0.0%) | 0.183 |
| Selected | Both changes | 1 | 0 / 2 (0.0%) | 2 / 2 (100.0%) | 0 / 2 (0.0%) | 0.073 |

## How certain is the comparison?

Each difference compares a changed training rule with the original rule on matching courses. A difference of +10 percentage points means ten more successes per hundred flights. The program averages training seeds within each course, then repeatedly resamples courses to estimate the 95% interval. This interval describes uncertainty across courses; it does not capture all variation across possible training seeds.

| Policy version | Change versus original | Difference (percentage points) | 95% course interval | Courses | Interpretation |
| --- | --- | ---: | --- | ---: | --- |
| Final | Future-reward correction | +0.0 | [+0.0, +0.0] | 2 | Integration-test result; no performance conclusion. |
| Final | Training-weight change | +0.0 | [+0.0, +0.0] | 2 | Integration-test result; no performance conclusion. |
| Final | Both changes | +0.0 | [+0.0, +0.0] | 2 | Integration-test result; no performance conclusion. |
| Selected | Future-reward correction | +0.0 | [+0.0, +0.0] | 2 | Integration-test result; no performance conclusion. |
| Selected | Training-weight change | +0.0 | [+0.0, +0.0] | 2 | Integration-test result; no performance conclusion. |
| Selected | Both changes | +0.0 | [+0.0, +0.0] | 2 | Integration-test result; no performance conclusion. |

An interval of [0, 0] from identical outcomes on a small course set does not prove the methods are equivalent. The raw JSON also records the interaction comparison between the two corrections.

## Which saved policy is being evaluated?

A checkpoint is a saved copy of a network's learned numbers. The **final** checkpoint is the policy at the last scheduled training update. The **selected** checkpoint is the earlier-or-final policy with the highest mean goal progress on the development courses. Ties use the smaller update count and then the checkpoint name. Selection is frozen before confirmation flights, so confirmation outcomes do not choose the winner.

| Training run | Selected checkpoint | Selected update | Final checkpoint | Final update | Same policy weights? |
| --- | --- | ---: | --- | ---: | --- |
| legacy/seed0 | [legacy/seed0/ckpt-i000100](<legacy/seed0/ckpt-i000100/policy.pt>) | 100 | [legacy/seed0/ckpt-final](<legacy/seed0/ckpt-final/policy.pt>) | 100 | Yes |
| conditional/seed0 | [conditional/seed0/ckpt-i000100](<conditional/seed0/ckpt-i000100/policy.pt>) | 100 | [conditional/seed0/ckpt-final](<conditional/seed0/ckpt-final/policy.pt>) | 100 | Yes |
| weighted/seed0 | [weighted/seed0/ckpt-i000100](<weighted/seed0/ckpt-i000100/policy.pt>) | 100 | [weighted/seed0/ckpt-final](<weighted/seed0/ckpt-final/policy.pt>) | 100 | Yes |
| conditional_weighted/seed0 | [conditional_weighted/seed0/ckpt-i000025](<conditional_weighted/seed0/ckpt-i000025/policy.pt>) | 25 | [conditional_weighted/seed0/ckpt-final](<conditional_weighted/seed0/ckpt-final/policy.pt>) | 100 | No |

## What these results do not demonstrate

- This integration test does not demonstrate a navigation improvement, faster training, or prevention of late training failure. A longer matched study with repeated training seeds and the reserved courses is still required.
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
- [SMOKE_ONLY.json](<SMOKE_ONLY.json>): The integration test's deliberately limited scope.
- [evaluation/development](<evaluation/development>): Development flight records.
- [evaluation/confirmation](<evaluation/confirmation>): Confirmation flight records.

This report is generated from the saved result files. It does not run training or evaluation. The study evaluator verifies the underlying records before producing its summary; regenerating this readable report alone does not repeat those checks.
