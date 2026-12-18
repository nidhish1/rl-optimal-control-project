# Experiment: survival consistency in frozen-model policy learning

For the complete fresh-session execution sequence, read `START_HERE.md`. The current release uses a CPU setup job, a short GPU check, twelve GPU training runs, CPU evaluation and frozen checkpoint selection, then a CPU comparison of the selected corrected movement policies in FP32 and INT8. The policy-quantization stage is specified at the end of this document.

## Research question and limits of the claim

Does correcting the critic's continuation calculation improve policy learning through the frozen GRU, and does weighting critic fitting by the probability of reaching each imagined state change that result?

The existing implementation has a demonstrable return-calculation inconsistency. The experiment tests its practical importance. It does not presume that correcting it will prevent collapse, outperform PPO, or reproduce SuperMimic. The GRU's prediction errors, collision underestimation and limited observation/state representation remain unchanged.

## Exactly what changes

For imagined step `t`, define:

- `r_t`: the model-based immediate reward already computed by the project.
- `c_t`: the probability of continuing after this step, conditional on reaching it. The current surrogate uses `(1 - collision_risk_t) × (1 - soft_goal_arrival_t) × plausible_t`.
- `w_0 = 1`; `w_(t+1) = w_t × c_t`: cumulative survival from the beginning of the imagined rollout.
- `V_t`: critic prediction of the remaining return from imagined state `t`.
- `gamma = 0.99`: discount on rewards farther in the future.
- `lambda = 0.95`: mixture between a one-step critic bootstrap and a longer recursively computed return.

The existing actor objective is preserved in all arms:

`J = sum_t gamma^t × w_t × r_t + gamma^H × w_H × V_H`.

The critic target is computed backward with terminal bootstrap `G_H = V_H`. The legacy recursion is:

`G_t = r_t + gamma × w_(t+1) × [(1 - lambda) × V_(t+1) + lambda × G_(t+1)]`.

The corrected recursion replaces `w_(t+1)` with `c_t`. A value predicted from state `t` is conditional on reaching state `t`; earlier survival probabilities should not be included again. When `w_t > 0`, `c_t = w_(t+1) / w_t`. After zero survival, the continuation is defined as zero, with no division by zero. Continuation values are not allowed to increase cumulative survival.

The second, separate choice is the critic's fitting loss:

- Uniform: mean of `(V_t - G_t)^2` over sampled imagined states.
- Prefix weighted: `sum_t w_t × (V_t - G_t)^2 / sum_t w_t`.

Prefix weights are detached from gradients and contain **no additional gamma factor**. Targets are also detached. This prevents the policy from changing the sample weights to reduce the critic loss. A batch with no surviving weight must not produce a division by zero or an optimizer update from unreachable states. Prefix weighting is an experimental choice, not a claim that every valid critic formulation must use it.

## Four arms: two independent switches

| Runner arm | Critic continuation | Critic loss weighting | Purpose |
|---|---|---|---|
| `legacy` | Cumulative `w_(t+1)` | Uniform | Re-run the current algorithm under the same experiment infrastructure |
| `conditional` | Conditional `c_t` | Uniform | Isolate the continuation correction |
| `weighted` | Cumulative `w_(t+1)` | Detached prefix `w_t` | Isolate reach-probability weighting |
| `conditional_weighted` | Conditional `c_t` | Detached prefix `w_t` | Test the combined change and interaction |

Comparing only `legacy` with `conditional_weighted` would confound two changes. All four arms are required for the main study.

## Shared conditions

Use policy-training seeds **0, 1 and 2** for every arm: 12 runs. Fix one world-model checkpoint and its calibration for all runs. The default checkpoint is the supplied `mixed+mpc-lead5/seed0/world-cal.pt`; record its full SHA-256 in every run.

Keep the following equal:

- Challenge task, map-derived subgoals, reward, goal termination surrogate and plausibility checks.
- Actor and critic architectures, initializations for corresponding seeds, normalization and clipping.
- Initial training-window pool, source order and sampling seed.
- Five-step history warm-up, rollout horizon 16 and 1,024 start windows per update in the main study.
- Actor objective, Adam settings, learning rate, gradient clipping and number of critic passes.
- Checkpoint schedule, total update budget and simulator evaluation course lists.

Use **training episodes only** to construct the initial-window pool. The two source directories are `data/flights-challenge/train` and `data/mpc-train-challenge/train`, matching phase 12's challenge-policy training inputs (`docs/phases/12-dream-speed/plan.md`, T0 header and T9 launch definitions). Validation courses are for evaluation/selection; test episodes are never policy-training data. Record selected episode counts and keep the source order fixed. Do not silently replace or rebalance the data for one arm.

The default main study runs **18,000 actor updates per arm and seed**, saving/evaluating updates **0, 250, 500, 1,000, 2,000, 4,000, 8,000, 12,000 and 18,000**. The final policy at 18,000 is the same checkpoint as the last grid point and must not count as an extra independent measurement. Phase 12's T15 record reports 11,811, 13,776 and 17,354 updates in its three original wall-budget runs, so 18,000 covers slightly beyond their largest update count. Each main run imagines 294,912,000 transitions at batch 1,024 and horizon 16.

The recorded study configuration fixes that budget/grid before the 12 main runs. Short CPU smokes may use smaller batches and fewer updates, but belong in separate output directories and cannot be pooled with the main study. A wall-budget stop is acceptable for a timing pilot; stopping main arms at different updates would change this protocol and must be reported as a deviation.

## Updates and time answer different questions

Primary learning curves use a **shared number of policy updates**. This prevents a faster arm from receiving more updates in the algorithm comparison. Record imagined transitions as well: with a fixed batch and horizon, they are `updates × batch_size × horizon`.

Also record elapsed time, setup time, rollout time, update time, checkpoint time, hardware and thread settings. Plot the same evaluated checkpoints against elapsed time to assess learning speed. Runs should be scheduled comparably, without one arm sharing an accelerator while another receives it alone. A fixed-update study with elapsed-time measurements does not recreate phase 13's original fixed-wall-time budget.

Charge the common model/data cost consistently. The existing phase-13 overhead record is 6,430.0 seconds (about 107.2 minutes), comprising GRU training and recorded data collection; calibration time was not recorded. Historical timing on another machine is context, not a new machine's measured compute cost. Report both policy-training time alone and total cost when making an end-to-end speed claim.

## Course separation and final-set lock

Proposed new challenge ranges:

| Role | Split | Absolute layout IDs | Index offset | Size |
|---|---|---|---:|---:|
| Development and checkpoint selection | `val` | 1430000-1430049 | 430000 | 50 |
| Final confirmation | `val` | 1440000-1440149 | 440000 | 150 |

The upload audit found no intersection with any actual dataset episode or any of the 11 entries in the repository's `data/planned-ranges.json`. This establishes **unused in the uploaded snapshot**, not unused by the live team. The local integration run subsequently used development IDs 1430000, 1430001, 1430010 and 1430011; those are development data from now on. The 1440000-1440149 scientific confirmation range remains untouched. The runner checks the supplied ledger automatically. If later-supplied records reveal overlap with other work, disclose that overlap and replace the affected confirmation range before using it to make an unseen-course claim.

These offsets are split-specific: test offset 430000 names IDs starting at 2430000, which are already used. Passing `--split val` matters. The proposed final set remains under the repository's `val` namespace but serves as this study's held-out confirmation because it is kept closed until the design is frozen.

Do not tune on spent phase-13 IDs 1420000-1420149 or reserved-test IDs 2450000-2450099 and describe them as fresh. Do not overwrite the existing range ledger with the TAR's older version.

The final range is opt-in. First complete development, fix code/settings and record the checkpoint-selection rule. Then `freeze` records the selected checkpoints and provenance. Only `confirm` may consume the final range. An explicit opt-in protects the study design; it is not a request to approve ordinary reversible code work. Once viewed, final outcomes cannot become a new tuning target while retaining the word “held-out.”

## Checkpoints and measurements

Evaluate every scheduled checkpoint on the same development courses in real PyBullet. Preserve failures and timeouts. Record mission success, collision, timeout, goal progress, simulator return, path length, flight time and decision latency. Save episode rows, course IDs, checkpoint/source hashes and configuration beside aggregate values.

Report **both final and selected checkpoints**. Select the earlier checkpoint by the maximum mean development goal progress; break ties by fewer training updates and then checkpoint label. Apply the rule identically to all arms and all seeds. Freeze this rule before final confirmation. Selected development scores are optimistic by construction; final-set scores estimate whether that selection transfers.

For each arm and seed, show success and goal-progress curves, its final value, its selected value, and the drop from development peak to final checkpoint. Show critic loss and survival-weight diagnostics alongside them as diagnostic quantities, not substitutes for simulator performance.

Compare outcomes on paired courses: each controller must face exactly the same sorted ID list. Report all three seed results and their mean. Average over training seeds within each course when computing a course-paired arm difference; keep the between-seed spread visible. Three seeds do not support sweeping claims about all training runs.

The prespecified contrasts are `conditional - legacy`, `weighted - legacy`, and `conditional_weighted - legacy`, plus the interaction `(conditional_weighted - conditional) - (weighted - legacy)`. Main outcome: final-checkpoint simulator mission success. Selected-checkpoint success, collisions, goal progress and speed are secondary. Report effect sizes and course-paired uncertainty; distinguish course uncertainty from training-seed uncertainty. Do not choose the winning metric after seeing results.

## Verification and completion

Analytic verification must include the three-step fixture from `current_state.md`, a nonzero terminal bootstrap, an earlier hard termination, zero surviving weight, and a nontrivial lambda mixture. Verify gradients remain absent from targets/weights and the four arms preserve the same actor objective. Legacy mode must preserve the original target behavior.

An integration run must load the actual supplied checkpoint, construct windows from actual training data, train briefly, save/reload a policy, and evaluate it in PyBullet. Passing this confirms the experiment can run; it does not establish improved performance.

A completed research contribution includes all 12 main training runs, development curves, a frozen selection record, paired final-confirmation episode files, final and selected checkpoint summaries, and an interpretation of the four contrasts. A valid negative result is still complete: for example, corrected returns agree with the mathematics but do not improve flight, weakening this explanation of collapse. Do not label the full study completed while these runs are outstanding.

## Quantization after completed policy training and evaluation

The subsequent deployment-cost comparison uses the development-selected `conditional` movement policy for each training seed, 0, 1, and 2. This target is fixed before final outcomes; do not choose a different variant or omit a seed after inspecting confirmation results. If the selected checkpoint is the initial zero-update policy or the selected policies fail navigation, retain and report that fact.

Convert the three selected policies' supported Linear layers to dynamic CPU INT8, preserving their observation normalization and action interface. Retain an unchanged FP32 copy of each source, then save and reload every INT8 artifact. The prediction network and critic are not targets of this conversion. No training update is performed by the quantizer.

Measure file sizes and fixed-input CPU latency for batch one and batch 128 separately. Fly all three selected policies in both precisions on the same fifty new challenge courses, IDs 1450000–1450049: 300 flights total. Both precisions receive the same map assistance, simulator settings, and 600-decision limit. Alternate precision order, preserve individual outcomes and trajectories, and distinguish fixed-input model-call time from controller decision time during flights.

The course range is distinct from policy development and confirmation, the earlier prediction-network example, and the deliberately separate short integration checks. The supplied records establish that it was unused in the available snapshot; they cannot establish activity on an unavailable live branch. Preserve the comparison as a fixed evaluation rather than tuning on its outcomes.

Report successes, collisions, timeouts, goal progress, storage, timing, all three seeds, and paired INT8-minus-FP32 differences with course-resampling uncertainty. No acceptable navigation-loss threshold has been declared, so do not automatically label a small measured difference equivalent or acceptable. A smaller checkpoint is not proof of lower batch-one latency. Zero successes in both precisions do not establish a useful controller or preserved quality.

The automatic output is `runs/policy-quantization/full/REPORT.md`, with `spec.json`, `results.json`, `episodes.csv`, trajectories, and three paired checkpoint directories. Completion requires the full training/evaluation records and frozen source identities; short integration outputs are explicitly marked and cannot satisfy the full workflow gate.
