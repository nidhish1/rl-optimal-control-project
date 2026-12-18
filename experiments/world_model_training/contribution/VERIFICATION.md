# Verification of the ordered DreamNav release

Verified on December 9, 2026. These are implementation and execution checks. The full twelve-run A100 experiment has not been executed here, and no navigation improvement is claimed from the short checks.

## Completed checks

| Check | Actual result | Evidence |
|---|---|---|
| Fresh Linux environment | Provisioned Python 3.12.12 and a new project environment; installed PyTorch 2.14.0+cpu and the pinned shared dependencies. No previous environment was reused. | `results/fresh_environment/verification.json` and `install_after_build_fix.log` |
| Dependency consistency | All 41 installed packages were compatible according to the package-manager check. | `results/fresh_environment/verification.json` |
| Physics simulator and supplied predictor | Imports, real physics steps, source checkpoint restoration, and finite predictions succeeded. | `results/fresh_environment/fresh-session-check.log` |
| New terminal and unrelated directory | Bootstrap repeated from `/tmp`; checks and the ordered verification ran with explicit project paths and without environment activation or PYTHONPATH. | `results/fresh_environment/repeat_from_tmp.log`; `results/ordered_workflow_check/ordered_workflow_verified.json` |
| Complete training data preparation | Read 2,347 training episodes, containing 250,210 recorded transitions and 227,515 eligible starts. Wrote the verified CPU cache. | `results/fresh_environment/full-cache-preparation.log` and `training_cache_manifest.json` |
| Main focused code checks | **118 tests passed** for the training calculation, training/evaluation, cache/recovery, policy conversion/loading, reports, environment, and compatibility of the earlier prediction-network conversion. | `results/release_checks/focused_tests.log` |
| Workflow and starter checks | **30 tests passed**, including 5 passing subtests, covering stage ordering, absolute paths, resource requests, interrupted status/report/metadata recovery, actual ZIP extraction, and preservation of existing files. | `results/release_checks/runner_starter_tests.log` |
| Total focused tests | **148 passed**. This is the focused release suite, not a claim that every historical repository test was run. | The two test logs above |
| GPU dependency resolution | The official CUDA 12.6 index resolved PyTorch 2.14.0+cu126 and its dependencies. This was a package-resolution dry run, not GPU execution. | `results/fresh_environment/gpu_package_resolution_dry_run.log` |
| Complete short experimental sequence | Executed training, development evaluation, selection, confirmation, policy quantization, paired flights, and both generated reports. **44 complete simulator flights** ran. | `results/ordered_workflow_check/` |

## Exact short experiment

The final verification was launched from `/tmp` using the new project's interpreter and an absolute path to `contribution/verify_ordered_workflow.py`. Its exact command, runtime, settings, and ordered stages are recorded in `results/ordered_workflow_check/ordered_workflow_verified.json`.

- Four policy-training rules: `legacy`, `conditional`, `weighted`, and `conditional_weighted`.
- One matched seed, 0; 100 training updates per rule; batch size 32; imagined horizon 16.
- Thirty-two supplied training recordings for this deliberately small execution check.
- Thirty-two actual development flights on courses 1459080–1459081.
- Development-only checkpoint selection, fixed before confirmation.
- Eight actual confirmation flights on courses 1459090–1459091.
- Quantization of the selected `conditional` policy at update 100.
- Four actual FP32/INT8 comparison flights on courses 1459100–1459101.
- Final elapsed time: 93.23 seconds on the verification CPU. This is an execution check, not a performance benchmark or estimate for the full GPU experiment.

The selected corrected policy had zero successes, one collision, and one timeout in each precision on its two quantization-check courses. These short results do not establish useful navigation or preserved navigation quality. The reports say so explicitly.

The full study's confirmation courses 1440000–1440149 and full policy-quantization courses 1450000–1450049 were not consumed by this short verification. Earlier development examples are disclosed in the technical protocol.

`results/ordered_workflow_check/source_verification.json` verifies that all four short training source identities and the quantization source identities match the delivered Python modules. Historical example outputs elsewhere remain labeled as historical or short tests; they do not satisfy the full workflow's completion gate.

## Environment and execution repairs included

The release supplies a Linux environment definition instead of using the historical macOS dependency list. Python is provisioned inside the project. Training and evaluation always use the project's interpreter. Every user command uses an absolute path, and the runner derives the project root from its own location.

The PyBullet source build is limited to four compiler processes and applies six explicit NumPy C-API pointer casts needed by the pinned build. The physics implementation is unchanged. The GPU profile pins the CUDA 12.6 PyTorch build rather than silently installing a newer CUDA requirement.

Data and map-route preprocessing occurs in the CPU setup job. A ten-update GPU job verifies the allocated GPU using the same 1,024-by-16 training dimensions before long training is allowed. Training saves an atomic recovery state every 250 updates, separate from the scientific checkpoint-selection schedule.

The runner reconciles its stage records with Slurm status. A timeout is not reported as continued successful execution. Corrupt interrupted run metadata can be preserved and restarted. A partial evaluation result without its readable report does not satisfy completion. Quantization requires the full verified study and selected policy identities.

## What remains to run on NYU

No actual NYU account login, Slurm submission, or A100 execution occurred in this verification environment. The course account and partitions are taken from the supplied computing instructions. The delivered workflow performs those checks in the actual allocated environment, then runs all twelve 18,000-update policies, full simulator evaluation, and the three-seed policy-quantization comparison.

Use `START_HERE.md` for that exact sequence. The short reports are proof of executable stages, not substitutes for the full experimental reports.
