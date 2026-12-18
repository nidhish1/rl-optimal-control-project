# Where this contribution fits

## Current project, verified from the upload

DreamNav already contains much more than the original GRU/PPO prototype. The latest substantial result is the December 4 frozen-GRU policy-training study in `docs/phases/13-frozen-gru-speed/`. Root `RESULTS.md` describes older work and is not the current project summary. Phase 03 was explicitly halted before execution; later phases supplied its evaluation machinery.

| Area | What already exists | Evidence in the repository |
|---|---|---|
| Difficult courses | Variable-width rooms, obstructing walls, gates, solvability checks, privileged A* routes | `dreamnav/layouts.py`; phase 01 results |
| World-model training | Multiple data mixtures, collision examples, planner-collected trajectories, five/ten-step collision-warning heads, calibration, three GRU training seeds | `dreamnav/train.py`, `model.py`, `calibrate.py`; phase 04 results; `runs/world-v2-matrix/` |
| Navigation fixes | Map-derived subgoals, stopping-distance safety veto, longer horizons, matched-course comparisons | `dreamnav/route_subgoals.py`, `veto.py`; phase 05 results and `docs/final-confirmation.md` |
| Transformer models | Small/large causal Transformers, context-regime diagnosis, extra seeds and calibration investigations | Phase 06-09 results and copied numerical artifacts |
| Ensembles | Three-member models, disagreement scoring, unanimous versus quorum acceptance, fallback-lock experiments | `dreamnav/planner.py`; phase 10-11 results |
| Learning inside the model | PPO in the frozen GRU and policy gradients through the frozen GRU; comparison against PPO in PyBullet | `dreamnav/dream.py`, `policy.py`; phase 12-13 specifications and phase 13 results |

These are repository findings. The ZIP has no Git history, so it does not establish who authored each part or who currently owns unuploaded work.

## The most relevant existing result

Phase 13 flew the following controllers on the same 150 challenge courses. Counts below are recovered from `docs/phases/13-frozen-gru-speed/score13.json`, using its rates and `n = 150`.

| Controller | Successes for training seeds 0 / 1 / 2 |
|---|---:|
| PPO trained in PyBullet, final checkpoint | 141 / 135 / 144 |
| PPO trained in the frozen GRU, final checkpoint | 31 / 46 / 78 |
| Policy trained by backpropagation through the GRU, final checkpoint | 0 / 0 / 0 |
| Same backpropagation policies, earlier selected checkpoints | 98 / 103 / 100 |
| GRU-MPC with privileged route subgoals, one world-model seed | 127 |
| Plain local GRU-MPC, same world-model seed | 13 |

The three policy-training arms use **privileged route subgoals**. They receive a nearby target obtained from the simulator's known map and true position. These high PPO results therefore must not be conflated with the earlier unprivileged PPO comparison, which completed zero of 100 challenge courses.

Here, **backpropagation through time (BPTT)** means calculating how a sequence of policy actions changes predicted rewards through the learned model, then using that derivative to update the policy. The **critic** is a second network that estimates the remaining return beyond an imagined state. The frozen GRU is the learned predictor; its weights are not updated during this policy training.

The documented BPTT result has a clear early peak followed by collapse. Selecting the earlier checkpoint retained a mean 66.89% success rate on fresh courses, while the final policies all scored zero. This is an observed failure worth investigating, not evidence that a particular mechanism caused it.

Phase 13 also records that the imagined environment underestimated collision frequency by about 6.3 times. Its hidden-state-drift diagnostic did not establish drift as the cause of collapse. Those explanations remain relevant even after correcting the return calculation.

## A concrete inconsistency in the current training algorithm

`dreamnav/dream.py::bptt_rollout` gives the actor cumulative survival weights: the probability that the imagined episode has continued up to each step. Its `td_lambda_targets` then uses those cumulative weights as though they were the probability of continuing for just one additional step. That counts earlier survival factors repeatedly in the critic's target.

For a three-step example with rewards `[0, 0, 1]`, continuation probability `0.5` at each step, no discounting and no terminal bootstrap:

- The reward at the third step should be weighted by `0.5 × 0.5 = 0.25`.
- The existing critic recursion gives the first state a target of `0.125`.
- Using the one-step continuation probability gives `0.25`, consistent with the actor's existing objective.

This establishes a mathematical inconsistency. It does **not** establish that this inconsistency caused the measured policy collapse. The controlled four-arm experiment in `experiment_protocol.md` separates that question from a second question: whether critic fitting should give less weight to imagined states that are unlikely to be reached.

## Inputs that are available

The selected supplied checkpoint is:

`runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`

SHA-256: `47598535a89ccd91f2519a1cb62373a9aee2d7548aa2fca6b9b47dbbd235e2d1`.

Its adjacent `training.json` records 400,242 training transitions, 60,322 validation transitions, best epoch 34, stopped epoch 42, and 1,528.98 seconds of world-model training. Its data combine sparse/challenge guided trajectories and sparse/challenge MPC trajectories.

Every episode in the uploaded dataset TAR was checked against its manifest:

| Split | Episodes | Transitions |
|---|---:|---:|
| Train | 5,234 | 600,563 |
| Validation | 873 | 100,457 |
| Test | 1,377 | 146,413 |
| Total | 7,484 | 847,433 |

Counts and collision-episode totals agree in all populated directories. No duplicate `(scenario, layout_id)` occurs across actual episode files. Old `data/flights` contains retired manifests only. The TAR's `planned-ranges.json` is older than the repository's: preserve the repository version when installing the data.

## What cannot be reconstructed from this upload

The latest `runs/phase06` through `runs/phase13` directories, their policy/Transformer checkpoints, and their raw flight CSVs are absent. Copied score JSON files support the tables above, but all paired flight statistics cannot be independently recomputed from raw episodes here. The separate faithful SuperMimic attempt is documented as paused at T7 on an absent branch. The frozen-GRU BPTT method is explicitly **not** a SuperMimic reproduction.

The new complete multi-seed GPU study has not been executed. Analytic fixtures, code tests, and short training/evaluation runs validate machinery; they do not demonstrate better navigation or explain the historical collapse.

## Why this work package is selected

It follows the latest stated question about learning policies efficiently in the existing world model, starts from an inspectable mathematical problem, and can use the supplied GRU and datasets. Its deliverable is a corrected compatible training path plus a controlled investigation of learning curves, stability and real-simulator performance. Adding a new neural architecture would duplicate substantial work. Sensor-built mapping remains an open navigation direction, but is deferred to keep this contribution focused on the policy-training question.
