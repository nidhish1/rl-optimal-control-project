# DreamNav: the complete experiment, in the order you run it

This guide starts with a new NYU session. It replaces the earlier setup and experiment instructions. It does not require an old terminal, an activated Python environment, a separate dataset TAR, or a guessed working directory.

**The order is: correct the training calculation → train movement policies → evaluate and select saved policies → quantize the selected corrected policies → compare the original and quantized policies.**

The training correction is implemented in this package. The full twelve-run experiment still needs to run. Corrected source code is not yet a successfully trained drone controller.

## 1. What this project does

DreamNav teaches a simulated drone to reach three targets while avoiding walls and obstacles. The simulator, PyBullet, computes movement and collisions. A successful flight reaches all three targets. An unsuccessful flight ends in a collision or reaches the time limit.

The project uses three different networks. A network is a program whose behavior is determined by numerical values learned from examples or rewards.

| Network | What it does | What happens here |
|---|---|---|
| Prediction network, also called the world model | Predicts the next observations and collision risk after a proposed action. | We load the supplied trained GRU checkpoint and keep its learned numbers fixed. GRU is its network design. |
| Movement policy | Reads an observation and chooses four movement commands. | We train this network, save it, evaluate it, and then quantize selected copies. |
| Critic | Estimates future reward from a predicted state and helps the policy learn. | We train it alongside the policy. The correction changes the calculation used to teach it. It is not needed by the final flight controller. |

Learning inside the prediction network lets the policy try many predicted movements without running every training step in the physics simulator. That is the connection to training speed. Complete flights in the physics simulator then establish whether the policy actually navigates successfully.

All policies in this experiment receive the same map assistance: a nearby target computed from the known simulator map and true drone position. Report this condition with the results. These experiments do not demonstrate navigation using only a physical drone's onboard sensors.

### The problem being tested

The earlier critic-training calculation counted some earlier risk of a flight ending more than once. Suppose a reward of 1 is available at the third step and reaching it requires surviving two earlier steps, each with probability one half. Its expected contribution is `0.5 × 0.5 × 1 = 0.25`. The original recursion produces `0.125`; the corrected recursion produces `0.25`.

This proves a calculation inconsistency. It does not prove that changing the calculation produces a better flying policy. The experiment compares the original and changed training rules under matching conditions to answer that question.

### The model we train is the model we later quantize

In this workflow, that model is the **movement policy**. Quantization uses policies produced by the corrected training runs, after evaluation and checkpoint selection.

The earlier GRU quantization report used the existing prediction network, a different network. It remains as a historical example under `contribution/QUANTIZATION_REPORT.md`. It is not a stage in this sequence.

## 2. Where to type commands and which computer does the work

**Type every command below in a terminal inside a CPU Jupyter session on NYU Cloud Bursting.** The runner requests GPU resources for the two stages that need them. You do not open a GPU Jupyter session for this workflow.

A **session** is the Jupyter environment open in your browser. A **batch job** is a separate task accepted by the university's scheduler, Slurm. Your terminal submits the job; Slurm runs it on an allocated computer. Closing the terminal does not itself cancel an accepted batch job. A job can still stop because of its own time limit or an error; its persistent status and logs record that outcome.

| Stage | Where you type | Resources used by the job | Maximum requested time |
|---|---|---|---:|
| Extract and verify files | CPU Jupyter terminal | Current CPU session | No separate job |
| `setup` | CPU Jupyter terminal | CPU: 4 cores, 12 GB memory | 2 hours |
| `gpu-check` | CPU Jupyter terminal | One A100; 4 CPU cores, 16 GB memory | 30 minutes |
| `train` | CPU Jupyter terminal | One A100; 8 CPU cores, 48 GB memory | 16 hours per submission |
| `evaluate` | CPU Jupyter terminal | CPU: 4 cores, 12 GB memory | 16 hours per submission |
| `quantize` | CPU Jupyter terminal | CPU: 4 cores, 12 GB memory | 4 hours |

These are limits, not predicted durations. Queue waiting time is additional. Interrupted training can continue from saved recovery state with the same command.

The course's computing instructions warn that a GPU instance can be shut down after 20 minutes of low GPU use. Installation, data preparation, and evaluation therefore run on CPUs. The GPU jobs perform actual policy-training calculations.

## 3. Start a fresh CPU session and upload the files

1. Download `DreamNav_Run.zip` and `start_dreamnav.sh` from the accompanying answer. The ZIP contains the code, environment definitions, supplied prediction checkpoint, and all 7,484 recorded flight files. Keep the starter's exact filename `start_dreamnav.sh`.
2. Connect to NYU VPN if you are off campus.
3. Open <https://ood.burst.hpc.nyu.edu/>.
4. Launch Jupyter with CPU resources. Where the form asks, use account `rob_gy_6323-2026fa`, CPU partition `n2c48m24`, and zero GPUs. If CPU, memory, and duration fields are available, request 4 CPUs, 12 GB, and 2 hours for the terminal and upload work. Batch jobs request their own resources and durations.
5. Open the new Jupyter session. Upload both files into your home directory, `/home/kc5511`, using the file browser **inside that Jupyter session**. Wait for the uploads to finish. Cloud Bursting compute-node home storage is separate from the Torch/login-node home mount; a file uploaded only through another system may not appear here.
6. Open a terminal inside Jupyter.

`$HOME` in the commands means your home directory. For your account, `$HOME/DreamNav_Run` becomes `/home/kc5511/DreamNav_Run`. Copy the commands themselves; do not include the terminal prompt.

Run:

```bash
bash "$HOME/start_dreamnav.sh"
```

The starter finds the matching uploaded ZIP, checks its size and content fingerprint, extracts it, and verifies every bundled file. It checks the required training recordings and prediction checkpoint. Browser suffixes on the ZIP filename are accepted if the contents match this release.

Success includes:

```text
FILES READY
```

The project is now at `$HOME/DreamNav_Run`. The environment is not installed yet; that is the next stage. The starter preserves any existing different project instead of overwriting it. Repeating it for this same unchanged release verifies the installation and preserves new experiment outputs.

The old `pip install -e ".[dev]"` and data-attachment commands are not part of this workflow. The starter and setup stage handle those responsibilities using explicit paths.

## 4. How to recognize completion

A `submit-...` command returns after asking Slurm to schedule a job. `Slurm accepted ... job ...` is a queue receipt. It does not mean the work has finished.

After submitting any stage, use:

```bash
bash "$HOME/DreamNav_Run/run.sh" status
```

`PENDING` means waiting for resources. `RUNNING` means executing. A line such as `setup: complete` means the workflow recorded successful completion. The line may also show the job number.

**Run one stage at a time. Advance only when the current stage reports `complete`.** The runner also refuses a later stage when its prerequisite is missing.

The `logs` command prints the recent output of a stage and the full log's location. It does not repeat the experiment. Each stage below gives its exact log command.

## 5. Stage 1 — Create the environment and prepare the data

**Type in:** CPU Jupyter terminal. **Runs on:** CPU batch job. **Reads:** the project, recorded flights, and supplied prediction checkpoint. **Produces:** the installed environment and verified training inputs.

Run:

```bash
bash "$HOME/DreamNav_Run/run.sh" submit-setup
```

The setup job performs these operations in order:

1. Checks Linux x86_64 and the basic build tools needed by the simulator.
2. Installs the pinned Python manager and creates Python 3.12.12 under this project, including the environment at `$HOME/DreamNav_Run/.venv`.
3. Installs the pinned Linux dependencies, including PyTorch 2.14.0 with CUDA 12.6, NumPy, simulator packages, plotting tools, and test tools. GPU-capable PyTorch can be installed on a CPU computer; the later GPU jobs use it.
4. Builds PyBullet when a prebuilt package is unavailable. The supplied build helper applies the NumPy compatibility correction needed by that build.
5. Installs the project into that exact environment.
6. Verifies 1,326 challenge training recordings plus 1,021 planner-generated challenge training recordings.
7. Prepares starting states and map routes from those recordings on the CPU, saving `workflow/cache/start_windows.pt`. This avoids repeating long CPU preprocessing during GPU allocations.
8. Imports the dependencies, loads the prediction checkpoint, checks the corrected arithmetic, and executes three simulator steps.

The cache contains prepared training data, not a learned movement policy. Expected data-preparation output includes `250210 recorded transitions` and `227515 eligible starting states`. A transition records an observation, an action, and what happened next.

Read progress:

```bash
bash "$HOME/DreamNav_Run/run.sh" logs setup
```

Check completion:

```bash
bash "$HOME/DreamNav_Run/run.sh" status
```

Advance when the output includes:

```text
setup: complete
```

The log also contains `CPU CHECK PASSED` and `SETUP COMPLETE`. A Gymnasium warning about casting observation bounds to float32 is not by itself a failure; the completion checks must still pass.

**No activation command is needed.** Every experiment uses `$HOME/DreamNav_Run/.venv/bin/python` automatically, including from a new terminal. Do not move the project after installing its environment.

## 6. Stage 2 — Check real GPU execution

**Type in:** CPU Jupyter terminal. **Runs on:** one A100 GPU. **Purpose:** check CUDA, the full batch dimensions, and saving a policy before starting long training.

Run:

```bash
bash "$HOME/DreamNav_Run/run.sh" submit-gpu-check
```

The job loads the prepared data and fixed prediction network. It creates a policy and critic, performs ten corrected training updates on the GPU, and saves a checkpoint. Each update uses 1,024 starting states and 16 predicted steps, the same dimensions as the full experiment.

This short policy is an installation check. The full experiment starts its own policies from the prescribed random initializations.

Read the output:

```bash
bash "$HOME/DreamNav_Run/run.sh" logs gpu-check
```

Check completion:

```bash
bash "$HOME/DreamNav_Run/run.sh" status
```

Advance when you see:

```text
gpu-check: complete
```

The log also contains `GPU CHECK PASSED` and identifies the GPU. Check files are under `workflow/gpu-checks/`, in a directory named with the job number. If CUDA is unavailable, the job stops here; long training has not started.

## 7. Stage 3 — Train the actual comparison policies

**Type in:** CPU Jupyter terminal. **Runs on:** one A100 GPU. **Reads:** the same prediction checkpoint and training data for every run. **Produces:** twelve policies, intermediate checkpoints, logs, and recovery states.

Run:

```bash
bash "$HOME/DreamNav_Run/run.sh" submit-train
```

### What a training update does

1. Select 1,024 starting states from recorded training flights. A short recorded history initializes the prediction network's memory.
2. Let the policy choose actions from those states.
3. Use the fixed prediction network to imagine 16 future steps for each starting state.
4. Score predicted goal progress and risk. The critic estimates reward beyond the short imagined sequence.
5. Calculate how changes to the policy's learned numbers would change those scores, then update the policy. Train the critic with the calculation assigned to this run.
6. Record losses and timing. Save recovery state every 250 updates and candidate policies at the declared checkpoints.

An update changes learned numbers. It is not a completed flight. Predicted training scores are not final navigation results; the next stage flies the saved policies in the physics simulator.

### Why there are twelve runs

| Folder label | Training rule | Purpose |
|---|---|---|
| `legacy` | Original return calculation and critic fitting. | Provides a comparison with the same data, budget, and machinery. |
| `conditional` | Corrected future-reward calculation. | Tests the identified correction. These policies are later quantized. |
| `weighted` | Original return calculation, with less critic-fitting weight on imagined states unlikely to be reached. | Tests that additional change separately. |
| `conditional_weighted` | Both changes together. | Tests the combination. |

A **seed** is a number that fixes a repeatable random starting setup. We use seeds 0, 1, and 2 for each rule. Corresponding seeds use matching starting conditions across rules. Four rules times three seeds gives twelve runs, reducing reliance on one lucky initialization.

Each run performs 18,000 updates. Candidate checkpoints are saved at updates 0, 250, 500, 1,000, 2,000, 4,000, 8,000, 12,000, and 18,000. A **checkpoint** contains the saved learned numbers. Several checkpoints let us see whether a policy improves early and deteriorates later.

The runner executes all twelve runs sequentially on its allocated GPU. You do not launch twelve terminals. The prediction network stays fixed throughout.

Read progress:

```bash
bash "$HOME/DreamNav_Run/run.sh" logs train
```

Check status:

```bash
bash "$HOME/DreamNav_Run/run.sh" status
```

Status shows an active run's last logged update and last saved recovery update. The second number is where it can resume following an abrupt stop. The main output directory is:

```text
$HOME/DreamNav_Run/runs/bptt-consistency/full/
```

For example, the corrected rule's first final policy is:

```text
$HOME/DreamNav_Run/runs/bptt-consistency/full/conditional/seed0/ckpt-final/policy.pt
```

That is the final checkpoint. Evaluation may select an earlier one for quantization.

Advance only when status includes both:

```text
train: complete
Full training: 12/12 runs complete.
```

If the job reaches its 16-hour limit first, wait until it has stopped and repeat the same `submit-train` command. Completed runs are retained; interrupted matching runs resume from saved state. Completed runs do not receive extra updates beyond their prescribed 18,000.

## 8. Stage 4 — Evaluate, select, confirm, and write the training report

**Type in:** CPU Jupyter terminal. **Runs on:** CPU batch job. **Reads:** all twelve completed runs. **Produces:** flight records, selected checkpoint paths, tables, a graph, and a readable report.

Run:

```bash
bash "$HOME/DreamNav_Run/run.sh" submit-evaluate
```

The job performs four substeps.

### 4A. Evaluate the saved policies on development courses

Every saved candidate flies the same 50 development courses, IDs 1430000–1430049. These are complete PyBullet flights. The evaluator records success, collision, timeout, goal progress, and timing.

There are nine candidate training updates per run. The evaluator also flies the separately named final checkpoint, which contains the same weights as update 18,000. This implementation therefore performs 12 runs × 10 saved-file evaluations × 50 courses = **6,000 development flights**. The final alias is not a tenth independent trained model or an additional selection candidate.

The graph shows navigation results against updates and elapsed training time. It can reveal early improvement followed by deterioration.

### 4B. Select one checkpoint for each run

Selection uses the highest average goal-progress score on the development courses: how much progress the drone made toward its three goals. Ties use fewer training updates, then the checkpoint name. Goal progress and successful completion are different measurements; both are reported.

The selected paths and their identities are written to:

```text
$HOME/DreamNav_Run/runs/bptt-consistency/full/frozen_study.json
```

“Frozen” means the choices are recorded before inspecting confirmation outcomes. You do not manually guess a policy path for quantization.

### 4C. Evaluate on separate confirmation courses

The selected and final policies fly 150 separate courses, IDs 1440000–1440149. These courses did not choose the checkpoint. Comparing selected and final policies shows whether stopping at an earlier saved version matters.

When the selected and final checkpoints contain identical weights, their confirmation flights are reused and the report identifies the duplicate. There are 24 report rows: four rules × three seeds × selected/final. Actual confirmation flights range from 1,800 to 3,600 depending on those identical checkpoints.

The report compares rules on matching courses, preserves the three seed results, and records uncertainty across courses. A better result here supports a conclusion about these experiments, not a guarantee for every possible seed or physical drone.

### 4D. Generate the report and graph

Read progress:

```bash
bash "$HOME/DreamNav_Run/run.sh" logs evaluate
```

Check completion:

```bash
bash "$HOME/DreamNav_Run/run.sh" status
```

Advance when you see:

```text
evaluate: complete
```

Using Jupyter's file browser, open:

```text
$HOME/DreamNav_Run/runs/bptt-consistency/full/REPORT.md
```

The report gives actual settings, successes, collisions, timeouts, differences from the original rule, uncertainty, and checkpoint selections. Open `development_curves.png` in the same directory for the learning curves. JSON and CSV files alongside the report contain the measurements.

A corrected calculation can still yield poor navigation because the predictor is imperfect or another problem remains. Record that result honestly. The experiment does not assume the correction will work.

## 9. Stage 5 — Quantize the selected corrected policies and compare them

**Type in:** CPU Jupyter terminal. **Runs on:** CPU batch job. **Reads:** the selected `conditional` policy for each seed after confirmation. **Produces:** three original copies, three INT8 copies, measurements, 300 flights, and the quantization report.

Run:

```bash
bash "$HOME/DreamNav_Run/run.sh" submit-quantize
```

**Quantization** changes many learned values to a representation using fewer bits. **FP32** means 32-bit floating-point numbers; **INT8** means 8-bit integers. This implementation converts the supported linear layers to CPU INT8 operations. Normalization, scaling information, some parameters, and outputs remain floating point; the complete file need not shrink to exactly one quarter.

The job proceeds in this order:

1. Verifies full training, the frozen selections, and completed confirmation records.
2. Reads the three selected `conditional` policies. That target rule is fixed in advance; final-course scores do not choose a different rule or winning seed.
3. Saves an unchanged FP32 copy of each policy and a separate INT8 copy, preserving normalization and action conventions.
4. Reloads every INT8 file and checks that the normal flight controller can use it.
5. Measures file size and model-call timing on the same CPU. Batch one corresponds to one policy decision. Larger-batch timing is reported separately.
6. Flies both versions on 50 new courses, IDs 1450000–1450049. Three seeds × two precisions × fifty courses gives **300 complete flights**.
7. Writes storage, timing, successful flights, collisions, timeouts, and paired differences into its report.

Original training checkpoints are preserved. INT8 copies are for **inference**, meaning using the trained policy to choose actions on CPU. They are not the starting point for continued gradient-based training.

Read progress:

```bash
bash "$HOME/DreamNav_Run/run.sh" logs quantize
```

Check completion:

```bash
bash "$HOME/DreamNav_Run/run.sh" status
```

The experiment is finished when the final stage reports:

```text
quantize: complete
```

Open:

```text
$HOME/DreamNav_Run/runs/policy-quantization/full/REPORT.md
```

Seed 0's deliverable files are:

```text
$HOME/DreamNav_Run/runs/policy-quantization/full/policies/seed0/fp32/policy.pt
$HOME/DreamNav_Run/runs/policy-quantization/full/policies/seed0/int8/policy.pt
```

The same structure exists for `seed1` and `seed2`. Keep the neighboring `training.json` files with the checkpoints.

A smaller file can make slower decisions, particularly for a small network. The report measures both size and time, then checks navigation. If the original policies already fail most courses, compressing them does not establish a useful navigation controller; the report states that limitation.

## 10. Recover after a closed session or interrupted job

Open another **CPU** Jupyter session through the same Cloud Bursting service, open its terminal, and run:

```bash
bash "$HOME/DreamNav_Run/run.sh" status
```

Do not reinstall simply because the browser session closed. The project, environment, job records, and completed output remain on compute-node shared storage.

| Message | Meaning and action |
|---|---|
| `PENDING` | Waiting for resources. Wait; do not submit a duplicate. |
| `RUNNING` | Active job. Read the stage's log. |
| Stage says `complete` | Advance to the next stage. |
| `incomplete; scheduler reports TIMEOUT` | Time limit reached. Once the job has stopped, repeat that stage's submission command. |
| `FAILED`, `CANCELLED`, or a log error | Inspect the exact log. A job number or partial output folder is not completion. |
| Setup log shows a failed network download | No policy has been trained. Once downloads are reachable, repeat `submit-setup`; completed packages/downloads can be reused. |
| `sbatch command is unavailable` | Return to the CPU Cloud Bursting Jupyter terminal specified in Section 3. The command cannot submit NYU jobs from your laptop. |
| `start_dreamnav.sh: No such file or directory` | Upload the starter under that exact name into this CPU Jupyter session's home folder. |
| No matching complete ZIP | Finish uploading the supplied ZIP into the same home folder; run the starter again. |
| Existing target is a different release | The starter preserves it. Rename that old `DreamNav_Run` folder in Jupyter's file browser, keeping its contents, then run the starter to create the new directory. Do not merge different releases into a partly trained study. |

Recovery state is saved every 250 training updates. Work after the latest save may be repeated after an abrupt stop. If a run ended before its first usable save, the runner preserves its interrupted directory and restarts that run from its original seed. It refuses changed code, data, or settings instead of mixing incompatible experiments.

Evaluation reuses verified completed groups of flights. An interrupted group of 50 or 150 flights repeats from that group's beginning. An interrupted quantization comparison is preserved separately, then restarted. Its previous partial measurements are not silently treated as a completed comparison.

This workflow starts independently of the old failed session and records fresh output. In the screenshot, the commands searched for the project directly under `/home/kc5511`. The new runner derives the project location from its own file and uses explicit paths.

## 11. What a completed contribution contains

“Submit a job” means send work to Slurm. It does not submit coursework to your instructor. A complete experiment means training, evaluation, selection, quantization, and comparison have all produced their verified results.

| Deliverable | Location under `$HOME/DreamNav_Run/` | What it shows |
|---|---|---|
| Calculation correction | `dreamnav/bptt_consistency.py` | Defines the corrected training calculation. |
| Training report | `runs/bptt-consistency/full/REPORT.md` | Whether the changed rules improve actual simulated navigation. |
| Learning graph | `runs/bptt-consistency/full/development_curves.png` | Navigation at saved updates and training times. |
| Fixed checkpoint choices | `runs/bptt-consistency/full/frozen_study.json` | Which policy was selected for each rule and seed before confirmation. |
| Quantization report | `runs/policy-quantization/full/REPORT.md` | Size, CPU timing, and navigation differences for selected corrected policies. |
| FP32 and INT8 policies | `runs/policy-quantization/full/policies/` | Three original and three converted checkpoint copies with metadata. |
| Supporting records | JSON, CSV, and evaluation subfolders beside the reports | Measurements behind the reported conclusions. |

Read the training report and describe whether the correction improved or worsened success, whether final policies declined relative to earlier selected policies, and how time relates to achieved quality. Then state the quantization report's measured size reduction, batch-one timing, and change in successful flights. Use the actual numbers, including negative results.

The package generates both reports automatically. You do not need to assemble a report from terminal messages or manually select checkpoint paths.

## 12. What the source files do

You do not run these separately for this workflow. The runner calls them.

| File | Responsibility |
|---|---|
| `run.sh` | Finds the project and correct interpreter. |
| `scripts/experiment.py` | Enforces order, submits resource-specific jobs, and displays status/logs. |
| `setup/environment.json`, `setup/requirements-linux.txt` | Declare pinned runtime and package versions. |
| `setup/bootstrap.sh` | Creates and verifies the environment. |
| `dreamnav/training_cache.py` | Prepares recorded starting states and routes on CPU. |
| `dreamnav/bptt_consistency.py` | Implements the original/corrected return calculations and optional weighting change. |
| `dreamnav/bptt_study.py` | Trains policies, saves checkpoints, and dispatches study evaluation. |
| `dreamnav/bptt_study_eval.py` | Runs flights and freezes checkpoint choices. |
| `dreamnav/study_report.py` | Writes the training report from verified results. |
| `dreamnav/policy_quantization.py` | Converts selected corrected policies and compares FP32 with INT8. |

The fixed prediction checkpoint is `runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`. Its SHA-256 is `47598535a89ccd91f2519a1cb62373a9aee2d7548aa2fca6b9b47dbbd235e2d1`. SHA-256 is a fingerprint of file contents used to detect a different or corrupted file.

## 13. What was verified before delivery

A real clean Linux installation was completed, its dependencies checked, the simulator executed, and the full training data prepared. A short sequence then trained all four rules, evaluated and selected policies, ran separate confirmation flights, quantized the selected corrected policy, and generated both reports. It performed **44 complete simulator flights**.

Those short runs use 100 updates, one seed, and separate small course sets. They verify execution. They do not establish improved navigation, faster training, or a quantization advantage. Their reports are visibly labeled as integration checks under `contribution/results/ordered_workflow_check/`.

The complete twelve-run A100 study and actual NYU scheduler submission were not executed in this verification environment. Account and partition settings match the supplied course instructions. The short GPU check verifies the allocated GPU before long training starts.

Exact verification records are in `contribution/VERIFICATION.md`. The formulas and controlled comparison design are in `contribution/experiment_protocol.md`.

### Computing references

- The supplied *HPC access instructions - Copy(2).pdf* specifies Cloud Bursting OOD access, account and partitions, batch submission from Jupyter terminals, and the GPU inactivity rule.
- [NYU: Bursting to the Cloud](https://services.rt.nyu.edu/docs/cloud/hpc_bursting_to_cloud/intro/) explains separate login-node and compute-node filesystem mounts. Use the course's OOD access instructions for this semester.
- [Slurm: sbatch](https://slurm.schedmd.com/sbatch.html) explains queue submission, job allocation, working directories, and logs.
