# Preserved study and new quantization protocol

Protocol ID: `dreamnav-static-ptq-qat-20261214-v1`.

The scope was checked against `DreamNav_Redesigned.pptx` slides 16–17 in actual presentation order, `DreamNav-Report-2-LaTeX-Updated.zip/main.tex` (actor quantization section), and the supplied `DreamNav_Run.zip` plus its runbook/queue helper. Historical results in those documents are not treated as results of this new run.

## 1. The corrected math remains in place

The original issue is in the critic's return target for the frozen-world-model BPTT study. BPTT means differentiating through the sequence of predicted states. The critic is the network estimating future reward. Let `w_t` be the probability of surviving to step `t` from the start of the imagined trajectory, and `c_t` the probability of surviving the next step given that step `t` has been reached.

The old recursion used accumulated survival again at every step:

\[
G_t^{\mathrm{old}}=r_t+\gamma w_{t+1}\bigl[(1-\lambda)V(s_{t+1})+\lambda G_{t+1}^{\mathrm{old}}\bigr].
\]

The corrected recursion uses one-step conditional survival:

\[
c_t=\begin{cases}w_{t+1}/w_t,&w_t>0,\\0,&w_t=0,\end{cases}
\qquad
G_t=r_t+\gamma c_t\bigl[(1-\lambda)V(s_{t+1})+\lambda G_{t+1}\bigr].
\]

At the horizon, the bootstrap is the critic value `V(s_H)`. Reward is `r_t`, `gamma` discounts future rewards, and `lambda` blends the next value estimate with the longer return. Reusing accumulated survival in each recursive step discounts earlier risk repeatedly. The actor's original prefix-survival objective is preserved. Weighting the critic's squared error by reach probability is a separate experimental switch.

The implementation already exists in the original `dreamnav/bptt_consistency.py`: `continuation_from_weights`, `td_lambda_targets`, `targets`, and `critic_loss`. This pack checks its original hash and does not replace it.

| Original arm | Return target | Critic fitting |
|---|---|---|
| `legacy` | Original accumulated-survival recurrence | Ordinary mean squared error |
| `conditional` | Corrected conditional-survival recurrence | Ordinary mean squared error |
| `weighted` | Original recurrence | Reach-weighted mean squared error |
| `conditional_weighted` | Corrected recurrence | Reach-weighted mean squared error |

The legacy arms are intentional controls for the comparison. Their presence does not indicate that the fix was undone.

## 2. Existing experiment and selection

The original study remains four variants × seeds 0, 1, 2 = 12 runs, 18,000 updates per run, 1,024 start windows per update, horizon 16, gamma 0.99 and lambda 0.95. The frozen GRU, actor objective, training data, environment, optimizers and checkpoint grid remain the original ones. The grid is 0, 250, 500, 1,000, 2,000, 4,000, 8,000, 12,000 and 18,000 updates.

The original evaluator uses 50 development courses (1430000–1430049), freezes checkpoint selection, and then evaluates selected and final checkpoints on 150 disjoint confirmation courses (1440000–1440149). The primary corrected-math outcome remains final-checkpoint mission success. Development selection and confirmation evidence are verified by the original implementation before the new quantization experiment.

The quantization source is fixed in advance to the **development-selected `conditional` actor for each seed**. This follows the existing policy-quantization protocol and does not choose a variant or checkpoint by the new test outcomes. A selected update of zero is retained and explicitly reported if that is what the frozen rule chose.

Original source/data/world hashes, the per-seed initial parameter identity, runtime identity and saved experimental settings are checked. New Python modules live outside the original `dreamnav` directory because the original trainer hashes its full Python source list.

## 3. Three distinct actor representations

The actor maps 44 observations to four commands through `44 -> 256 -> 256 -> 4`, with Tanh after each Linear layer. Observation normalization and the controller interface are copied unchanged.

| Arm | Preparation | Final executed representation |
|---|---|---|
| `fp32` | Byte-identical copy of the selected original actor | Original floating-point actor |
| `static_ptq` | Separate copy, calibrated on training observations; zero optimizer updates | Converted static quantized Linear layers |
| `qat_int8` | Separate copy initialized from the original actor; fixed-budget training against the frozen original actor's commands | Converted static quantized Linear layers after QAT |

PTQ means post-training quantization: calibration measures useful numeric ranges without further fitting weights. QAT means quantization-aware training: the student sees simulated rounding/clipping during fitting, then is converted to a real integer execution model. QAT is action-output distillation here; it is not a second RL experiment or reward-based fine-tuning.

Each Linear layer has a quantization/dequantization boundary. Its weights are `qint8` and its actual input/output activations are `quint8`. Tanh, normalization and other controller operations remain FP32. This is explicitly a mixed-precision actor with static INT8 Linear operations, not a claim that every operation in the entire controller is integer arithmetic. The GRU and critic are outside the intervention.

The implementation uses the installed PyTorch static quantization APIs and an available CPU backend. It does not install or upgrade the project's runtime. Execution hooks require three static quantized Linear operators with quantized inputs and outputs. The converted PTQ and QAT actors are saved, reloaded using `weights_only=True`, and required to reproduce the converted outputs exactly. A fake-quantized floating-point model or dynamic INT8 model cannot satisfy this check. See the official [PyTorch 2.14 quantization API](https://docs.pytorch.org/docs/2.14/quantization-support.html) and [QuantStub documentation](https://docs.pytorch.org/docs/2.14/generated/torch.ao.quantization.QuantStub.html).

## 4. Fixed data and QAT settings

The documents specify the comparison but do not specify every QAT hyperparameter. The following choices are therefore new, explicit protocol decisions. They are locked in `dreamnav_finish/protocol.py` before observing these evaluation results.

| Setting | Value |
|---|---|
| PTQ calibration observations | 8,192 |
| QAT training observations | 32,768 |
| Diagnostic/timing observations | 2,048 |
| Input sampling seed | 1460000 |
| QAT target | Frozen FP32 actor's four output commands |
| QAT loss | Mean squared error over the four commands |
| QAT optimizer | Adam, learning rate 0.0001 |
| QAT budget | 2,000 updates for each of three seeds |
| QAT batch size | 256 |
| Gradient norm limit | 1.0 |
| Activation observer freeze | After update 1,500 |
| QAT recovery checkpoint | Every 100 updates, including optimizer/observer/sampler state |
| Deployment checkpoint | Fixed final QAT update; no score-based selection |
| PyTorch threads for timing/evaluation | One |

All observations come from the original training recordings through the verified cache. The three groups use disjoint sampled **rows**, not disjoint episodes; this distinction is retained in the evidence. No development, confirmation or new evaluation courses supply calibration or QAT fitting data. The exact observations, source row indices, layout IDs, and data/cache hashes are saved.

## 5. Matched navigation evaluation

The new course range is **1460000–1460049**, disjoint from the recorded training, development, confirmation and older dynamic-quantization ranges. A range collision with the supplied records stops execution. The code cannot establish whether a course was used in an unrelated experiment absent from those records; the result specification states that limit.

The full evaluation matrix is:

\[
3\text{ training seeds}\times50\text{ courses}\times3\text{ actor representations}=450\text{ flights}.
\]

Every triplet uses the same seed's source actor, same course, same original controller/environment settings, and one current CPU allocation. The maximum is 600 steps, or 60 simulated seconds at 10 decisions per second. Arm order rotates through all six permutations to distribute order effects. Seeds are interleaved within courses.

Every committed triplet has a JSON record plus raw NPZ evidence. An interrupted triplet is retained as partial attempt evidence and rerun as a complete triplet; it is never counted as three completed flights. Earlier committed triplets are reused. Simulator seeding and source hashes are checked. Quantized policies can legitimately take different actions and trajectories; matched courses do not imply identical trajectories.

## 6. Measurements and interpretation

- **Navigation:** success, collision, timeout, goal progress, return, path/flight duration, and raw actions and trajectories.
- **Artifact size:** comparable deployed actor checkpoint bytes for each representation; QAT optimizer/recovery files are separate training overhead.
- **Forward latency:** primary batch-one calls on fixed normalized diagnostic observations; 50 warm-up calls and 300 measured calls per arm. Batch 128 is a secondary throughput measurement. Raw timings and CPU/runtime identity are saved.
- **Decision latency:** route/context selection plus controller action computation, including normalization and quantization boundaries; per-decision samples and missed 100 ms control deadlines are saved.
- **Preparation cost:** PTQ preparation, calibration and conversion have separate timings. QAT records initial calibration, optimization and conversion timings, plus recorded active time that also includes model preparation, teacher-target computation and recovery I/O. Lost work after an unsaved interruption is excluded from those counters and remains part of scheduler allocation time.
- **Training resource cost:** original per-update elapsed measures are retained alongside Slurm elapsed allocation time and allocated CPU/GPU/resource fields. The training counter alone excludes interrupted/lost work and cannot stand in for total resource cost.

Paired differences use the same courses; summaries retain per-seed metrics and a paired-course bootstrap that averages seeds within each course. Three training seeds remain only three training seeds. The report does not turn the 450 correlated flights into 450 independent training replications or assume that a smaller model must be faster.

The older dynamic INT8 experiment is retained under its original directory when present. It does not satisfy the new static PTQ/QAT experiment. Historical PPO, GRU, Transformer or online-model findings are context, not reruns included in this pack.

## 7. Analysis archive

| Location inside `data.zip` | Contents |
|---|---|
| `status.json` | Complete/partial flag, reason, required-stage status, omissions and consistency warnings |
| `manifest.json` | Captured file paths, byte counts, SHA-256 hashes, copy consistency |
| `scheduler.json` | Queue/accounting snapshot for experiment jobs and resource costs |
| `DreamNav_Run/runs/bptt-consistency/full/` | Original 12-run histories, checkpoints, frozen selections, evaluations and reports |
| `DreamNav_Run/runs/policy-ptq-qat/full/` | New protocol, inputs/indices, actors, QAT recovery/trace, 450 flight records, timings, summary and report |
| `DreamNav_Run/runs/policy-quantization/full/` | Earlier dynamic INT8 evidence, if present |
| `DreamNav_Run/workflow/` | Job receipts, logs, audits, recovery records and failure evidence |
| `DreamNav_Run/dreamnav/` and selected supporting paths | Original source, dataset manifests, frozen world checkpoint and setup identity |
| `finish_pack/` | Exact add-on implementation, tests, documentation and release manifest |

The collector excludes virtual environments, compiler/download caches, the prepared window cache, the original raw training corpus, and unrelated home files. Training identities/manifests and the exact sampled quantization inputs remain included. The original dataset archive is already available separately. File changes during collection downgrade the archive to partial; CRC and SHA-256 are checked before publication.
