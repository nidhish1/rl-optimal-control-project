> Historical technical reference from the previous package. Use the current START_HERE.md for setup and commands. The revised package adds an INT8 checkpoint loader in model.py and readable reports; the training mathematics described here is unchanged.

# Your DreamNav contribution: investigate why further training ruins the controller

## The recommendation

Take ownership of **correcting and evaluating the future-reward calculation used to train the drone policy inside the frozen learned simulator**.

The uploaded implementation contains a reproducible mathematical inconsistency. The team's latest saved results also show a major unresolved failure: the relevant learning method produces useful early policies, then produces final policies that finish none of 150 fresh courses. These are two separate facts. The proposed experiments test whether fixing the first changes the second.

This package contains working implementation and evaluation code, mathematical tests, baseline-preservation tests, and a short local integration run. It does not contain a completed three-seed, long-training experiment or a claim that the correction has solved the collapse.

## 1. What the current project is doing

A **controller**, also called a **policy**, is the program that chooses a movement from the current observation. Its input is the existing 44-number observation; its output is four movement commands.

The **physics simulator**, PyBullet, computes an actual simulated flight using the drone dynamics, its stabilizing controller, and the obstacle geometry. The **learned simulator**, called the world model, is a neural network trained from recorded flights. It predicts the next observation and collision likelihood from an observation, a proposed movement, and remembered information from earlier steps.

The project originally compared navigation methods. The latest work additionally asks whether practising inside the learned simulator produces a useful policy faster than practising inside PyBullet. The December 3 project specification records that focus; it is not something the reader was expected to know already.

Three policy-training methods have been implemented:

| Method in the files | Plain-language meaning |
|---|---|
| P-sim | Run flights in PyBullet and train a policy with PPO, the project's existing reinforcement-learning algorithm. |
| P-wm | Use the GRU to produce imagined flight experience, then train a policy with PPO. |
| B-wm | Calculate how the imagined reward changes when policy parameters change, using derivatives through the GRU, then update the policy directly. |

The recommended contribution modifies the critic training in **B-wm**. GRU means gated recurrent unit: the neural-network component that carries a remembered state from one prediction to the next. BPTT means backpropagation through time: passing derivative information backward through the sequence of predicted steps to update the policy.

The current experiment uses route subgoals supplied from the simulator's map. A subgoal is a nearby point along the route. Every compared policy in this study receives the same type of subgoal. This study concerns policy learning under that shared information setting.

## 2. What is already finished in the shared repository

Read `contribution/current_state.md` for the evidence inventory. The main README is older than the latest source and phase records.

The repository already includes challenge courses, trained GRU variants, causal Transformer implementations and experiments, collision forecasting/calibration, a braking veto, known-map route subgoals, model ensembles, ensemble fallback tests, PPO inside a learned model, and direct-gradient policy training. A plain Transformer replacement, collision calibration, or simply adding imagined training would repeat work already present.

Phase 13 contains these recorded results on the same 150 fresh courses:

| Controller | Successful courses, three independently trained policies |
|---|---|
| PPO trained in the physics simulator | 141 / 135 / 144 |
| PPO trained in the frozen learned simulator | 31 / 46 / 78 |
| Direct-gradient policy, earlier selected checkpoints | 98 / 103 / 100 |
| Direct-gradient policy, final checkpoints | 0 / 0 / 0 |

The three numbers are three training runs, not three different course lists. A **checkpoint** is a saved copy of the network at a particular point during training. Earlier checkpoints were chosen using development courses, then flown on the fresh courses.

These results are supported by the included phase-13 scoring files. The ZIP does not contain the original latest policy checkpoints or every underlying episode log. Therefore this package starts a new controlled study; it does not claim to reproduce the historical policies exactly.

`contribution/results/team_recorded_results.png` shows the recorded rise and collapse. Its source data are `docs/phases/13-frozen-gru-speed/curves13.json` and `score13.json`.

## 3. Exactly what is wrong

The policy imagines 16 future steps. It adds the predicted rewards from those steps and asks a second neural network, the **critic**, to estimate the reward that would remain after the 16th step. The critic receives the normalized observation and outputs one number: estimated future reward.

The critic must learn a calculation consistent with the reward calculation that guides the policy. Two different probabilities are needed:

- **Chance of reaching a step:** includes all earlier opportunities for the trajectory to stop.
- **Chance of continuing one more step:** assumes the current step has already been reached.

The original actor calculation uses the first quantity correctly for its defined imagined objective. The original critic recursion uses that cumulative quantity repeatedly, instead of the second quantity. Earlier stopping risk is consequently counted again.

### An exact numerical example

Suppose a reward of 1 is obtained at the third decision, there are no earlier rewards, and there is a 50% chance of continuing between successive decisions. Reaching the third decision requires two continuations:

`0.5 × 0.5 × 1 = 0.25`.

The old critic recursion multiplies the chance of reaching decision 2 (0.5) by the chance of reaching decision 3 (0.25):

`0.5 × 0.25 × 1 = 0.125`.

The earlier stopping chance appears twice. The executable check in this package produces the original 0.125 and corrected 0.25 exactly.

### The equations and their inputs

Let `w[t]` be the cumulative probability of reaching step `t`, and `c[t]` be the probability of continuing from `t` to `t+1`. For a reachable step:

`c[t] = w[t+1] / w[t]`.

The corrected target is:

`G[t] = r[t] + gamma*c[t]*((1-lambda)*V[t+1] + lambda*G[t+1])`.

Here `r` is the immediate predicted reward, `V` is the critic's estimate, `G` is the training target, `gamma=0.99` discounts later rewards, and `lambda=0.95` mixes shorter critic-based estimates with longer predicted returns. The final target uses the critic's terminal estimate. All values remain exactly as configured in the original method except the continuation factor in the corrected arms.

When `w[t]` is zero, the state is unreachable and its continuation is defined as zero. No arbitrary small-number clamp changes valid, tiny probabilities.

### The second intervention

The old critic trains on every row of the imagined rollout, even rows after a hard implausibility termination. The actor has already stopped counting those rows. The weighted critic uses each row's detached probability of being reached, excludes zero-support inputs before neural-network evaluation, and divides by the sum of weights. An entirely unsupported minibatch skips the optimizer step, including Adam's stored momentum update.

This weighting is a separate experimental choice. It is not assumed to improve performance.

## 4. What the new code does

| File | Responsibility |
|---|---|
| `dreamnav/bptt_consistency.py` | Correct conditional return targets; original-target control; optional critic weighting; wrapper that calls the original actor rollout. |
| `dreamnav/bptt_study.py` | Exact arithmetic check; matched policy training; diagnostic logs; policy and optimizer checkpoints; deterministic resume; CLI. |
| `dreamnav/bptt_study_eval.py` | Matched flights; development checkpoint selection; frozen final-course specification; paired comparisons; CSV, JSON and curve plots. |
| `tests/test_bptt_consistency.py` | Independent mathematical examples and actor/gradient preservation. |
| `tests/test_bptt_study_training.py` | Exact old/new baseline training comparison, first-update control, optimizer masking, resume, and simulator loading. |
| `tests/test_bptt_study_eval.py` | Selection, data/checkpoint identity, matched settings, incomplete-run rejection, and paired scoring. |
| `scripts/attach_dreamnav_data.py` | Add raw flight episodes from the supplied TAR while preserving the newer course ledger. |
| `scripts/submit_bptt_study.sh` and two `.slurm` files | Submit GPU training followed by CPU flight evaluation on the course's Cloud Bursting system. |
| `contribution/run_local_smoke.py` | Short, reproducible training-to-flight integration using the included 32-episode subset. |

The existing `dream.py`, `policy.py`, `model.py`, controller, physics and checkpoints retain their original implementation. The new policy uses the existing `policy+subgoal` loading interface. No new neural-network architecture is required.

## 5. The four comparisons

| Internal name | Critic target | Critic fitting |
|---|---|---|
| `legacy` | Original cumulative calculation | Original equal-weight fitting |
| `conditional` | Correct one-step continuation | Original equal-weight fitting |
| `weighted` | Original cumulative calculation | Reachability-weighted fitting |
| `conditional_weighted` | Correct one-step continuation | Reachability-weighted fitting |

This is one controlled study, not four alternative projects. Comparing `conditional` with `legacy` isolates the return correction. Comparing `weighted` with `legacy` isolates weighting. The combined arm determines whether the two changes interact.

The full study holds the GRU, data, actor objective, policy architecture, critic architecture, starting random seed, minibatch permutation schedule, horizon and optimizer settings fixed. Each arm runs three training seeds. Each seed initializes a different network, but all four arms sharing a seed start from identical network parameters.

Each run has 18,000 policy updates, 1,024 sampled starts per update and 16 imagined steps per start: 294,912,000 imagined transitions per run. The recorded historical final runs had 11,811, 13,776 and 17,354 updates, so 18,000 reaches their late-training regime. The new runs use matched update counts rather than stopping all runs at the same wall-clock time. Both updates and measured time are recorded.

Full policy-start data: `data/flights-challenge/train` and `data/mpc-train-challenge/train`, together 250,210 transitions and 227,515 eligible starts. These differ from the 400,242 transitions used to train the frozen GRU.

## 6. Verified here, and what remains

The targeted combined test run passed **61 tests**, including the existing BPTT and dream-reward tests. The exact test output is in `contribution/results/verification.log`.

The important checks are behavioral: the legacy trainer produces exactly the original actor and critic weights after three updates; all arms share the same first actor update; corrected targets match independent calculations; resuming a saved run preserves parameters, optimizer state and random draws; a new checkpoint loads and executes through the existing simulator controller.

The short integration run uses 32 real training episodes, 100 updates per arm and two complete development courses per checkpoint. Two additional courses exercise the frozen-checkpoint confirmation pipeline. Its record is under `contribution/results/local_smoke/`, with `SMOKE_ONLY.json` describing its limits. It is far shorter than the 18,000-update study and cannot show that collapse has been prevented. None of the four final policies completed either development course after this short training. The 150-course scientific confirmation set remains unused.

**Remaining empirical work:** execute the full 12 training runs, evaluate their learning curves, and fly the frozen selected and final policies on the new confirmation courses. The implementation for these stages is complete. The long GPU experiment has not been run in this chat.

## 7. First action: reproduce the exact error

Extract this ZIP. Open a terminal in the extracted project folder, the folder containing `pyproject.toml` and `START_HERE.md`. With the project's Python environment active, run:

```bash
python -m dreamnav.bptt_study check
```

This command does not train a drone. It executes the small calculation above and writes `runs/bptt-consistency/check/calculation_check.json`. A successful run prints `"status": "passed"`, `"legacy_target": 0.125`, and `"corrected_target": 0.25`. This is the first piece of your contribution that you can explain and verify without understanding the entire repository.

If dependencies are not installed, use the setup steps in the next section first. The identical calculation's already executed output is included under `contribution/results/calculation/`.

## 8. Run the full study on NYU Cloud Bursting

The course instructions specify Open OnDemand at https://ood.burst.hpc.nyu.edu/ and the course account `rob_gy_6323-2026fa`. Off campus, connect to NYU VPN first. Open a terminal through the Cloud Bursting workspace. Upload and extract this project ZIP, and upload the original dataset TAR. Work from the project folder.

Use Python 3.12 or 3.13, as required by the project. These commands create a project environment and install the declared dependencies:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The first line should report Python 3.12 or 3.13. If your terminal's default Python is older, use the available Python 3.12 interpreter to create `.venv`; the project itself requires that version range.

Attach the supplied data. The command below assumes the TAR is in the directory immediately above the project folder and retains its uploaded filename:

```bash
python scripts/attach_dreamnav_data.py '../dreamnav-datasets(2).tar'
```

It copies actual episode files while retaining the newer `data/planned-ranges.json`. The TAR's copy of that ledger is older and must not replace the repository's copy. If the upload is stored somewhere else, use its actual path as the single argument.

Run the checks:

```bash
python -m dreamnav.bptt_study check
python -m pytest tests/test_bptt_consistency.py tests/test_bptt_study_training.py tests/test_bptt_study_eval.py tests/test_bptt.py tests/test_dream_reward.py -q
```

Submit the complete experiment:

```bash
bash scripts/submit_bptt_study.sh
```

The script prints two job identifiers. The first job uses one A100 for the 12 sequential training runs. The second starts only after successful training and uses the CPU partition for flight evaluation. Separating the jobs avoids leaving an allocated GPU idle during prolonged CPU evaluation. The Slurm scripts have been syntax-checked locally; no NYU job was submitted from this chat.

Training progress appears in `dreamnav-bptt-<job>.log`; flight evaluation appears in `dreamnav-bptt-eval-<job>.log`. Generated results go to `runs/bptt-consistency/full/`. The A100 job requests 16 hours; actual runtime depends on that system. The historical per-update timings imply an order of several GPU hours for the 12-run study, with additional CPU evaluation time. This is an estimate, not a measured runtime for the new implementation.

If a job is interrupted, the batch runner recognizes existing runs. A partial training run resumes from its last saved optimizer/RNG checkpoint; completed matching runs are skipped. Completed evaluations are reused only when their checkpoint and raw-result fingerprints still match.

## 9. How evaluation avoids selecting a misleading success

The defaults designate 50 development courses, IDs 1430000-1430049, and 150 separate final-confirmation courses, IDs 1440000-1440149. They do not overlap the uploaded data or the repository's recorded ranges. The local integration run has now used development IDs 1430000, 1430001, 1430010 and 1430011. The scientific confirmation range remains untouched. Usage in an unuploaded live branch cannot be established from this snapshot.

Development flights measure all saved checkpoints. The rule selects the checkpoint with the highest mean goal progress, breaking ties by earlier update count. The program then writes `frozen_study.json`, pinning settings, policies, data identities, selections and final course IDs before flying final courses.

Both the selected checkpoint and the final checkpoint are reported. A good early checkpoint cannot hide a bad final one. Success, collision and timeout are separate outcomes. A confidence interval for a comparison resamples matched courses after averaging the three training seeds; the individual seed results also remain visible.

At completion, inspect:

- `results.json`: complete numeric summary and paired comparisons.
- `development_curves.png`: goal progress, success and collisions against updates and elapsed time.
- `development_curves.csv`: every plotted measurement.
- `confirmation_table.csv`: each seed's selected and final results on fresh courses.
- Each evaluation directory's `episodes.csv`: course-by-course outcomes.

## 10. When this contribution is complete

The contribution is complete when the working implementation, mathematical/integration tests, all 12 trained runs, matched development curves, frozen confirmation results, and your interpretation of those results are present.

A positive result would show that a specified critic change reduces the late deterioration or improves final course completion under matched training. A negative result can still show that the arithmetic error was real but was not sufficient to explain the collapse. If the rerun legacy arm does not collapse, the conclusion must explicitly say the historical failure was not reproduced.

This is a substantial learning-algorithm and experimental responsibility. It does not require claiming to have invented GRUs, PPO or a new simulator, and it does not require pretending the existing teammate results are yours. You can accurately describe the new work as: **“I investigated inconsistent future-reward targets in the frozen-world-model policy learner, implemented conditional continuation and a separate reachability-weighted critic, and tested their individual and combined effects on learning stability and navigation.”** The last part becomes a completed experimental claim only when the long study has actually finished.
