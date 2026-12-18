# Extended DreamNav research snapshot

This directory contains the separate source version used for the frozen-GRU policy-training study, the corrected critic return equation, reach-weighted critic fitting, and the recovered HPC results. It is not an overlay on the earlier `dreamnav/` package at the repository root. Use a separate environment and run commands from **this directory**.

## Code and evidence

| Location | Contents |
| --- | --- |
| `dreamnav/dream.py` | Original imagined-rollout and critic training implementation; the legacy target remains available for comparison. |
| `dreamnav/bptt_consistency.py` | Conditional continuation and optional reach-weighted critic loss. |
| `dreamnav/bptt_study.py` | Matched four-condition policy training. |
| `dreamnav/bptt_study_eval.py` | Development evaluation, frozen checkpoint selection, confirmation evaluation. |
| `dreamnav/study_report.py` | Report generation from saved results. |
| `tests/` | Original and extended research tests, including the return-calculation regression tests. |
| `docs/phases/` | Historical research phases, analysis scripts, and experiment specifications. |
| `contribution/experiment_protocol.md` | Original controlled-study protocol. |
| `runs/bptt-consistency/full/REPORT.md` | Actual recovered scientific report, not a smoke test. |
| `runs/bptt-consistency/full/` | All saved study policies, logs, measured curves, frozen selections, raw development and confirmation flight records. |
| `runs/policy-quantization/full/` | Completed earlier **dynamic** INT8 experiment; not static PTQ or QAT. |
| `finish_pack/` | Complete later parallel-workflow and static PTQ/QAT implementation and tests. The production static PTQ/QAT study did not finish; no such result is claimed. |
| `hpc_helpers/` | Original and repaired setup, scheduler and collection scripts for historical reference. |
| `provenance/` | Original release identities and recovered collection metadata. |

## Completed critic-training study

The recovered study contains 12 completed runs (four conditions, three seeds each), 216,000 training updates, 6,000 development flights, and 3,600 confirmation flights. The selected-checkpoint mission-success counts were 326/450 (legacy), 177/450 (conditional), 312/450 (weighted), and 107/450 (conditional weighted). All four final-checkpoint groups achieved 0/450 successes. The correction addresses the mathematical recurrence; it did not resolve empirical policy collapse.

Read [REPORT.md](runs/bptt-consistency/full/REPORT.md) for the full results, uncertainty intervals and checkpoint choices. Historical results and small integration checks retain their original labels and are not additional full-study runs.

## Inspect results without running an experiment

From the repository root:

```bash
cd experiments/world_model_training
python -m dreamnav.study_report runs/bptt-consistency/full
```

The report is already included; the command above only regenerates the text report from saved measurements. Do not run the original HPC coordinator just to inspect results.

## Run source or tests

Use Python 3.12 in this directory, separate from the repository-root environment. The exact Linux dependency definition used for the study is in `setup/`; the project metadata is `pyproject.toml`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest tests/test_bptt_consistency.py -q
```

On systems without compatible PyBullet wheels the original `setup/bootstrap.sh` handles building the pinned simulator. The original `START_HERE.md` and `README.md` describe the **historical full release and NYU scheduler environment**, not a new ready-to-run bundle. Do not blindly follow the old installation or submission commands: this repository intentionally does not include the original large recorded flight files, and does not carry live scheduler state. Some archived metadata retains original HPC absolute paths and job IDs for provenance.

For exact training reproduction, restore the original recorded dataset from the original `DreamNav_Run.zip` with the helper below. The helper verifies the original ZIP identity and every restored recording against the release manifest; it never overwrites a different file.

```bash
python restore_recorded_data.py /absolute/path/to/DreamNav_Run.zip
```

Use a fresh output directory for any new experiment so the recovered scientific evidence stays unchanged. See `contribution/experiment_protocol.md` and `python -m dreamnav.bptt_study --help` for the original training/evaluation interface. The original release's `bundle_manifest.json` is retained as provenance and describes the *full* original release (including the omitted recordings and original documentation); it is not a manifest of this combined repository.

The parallel pack's scheduler configuration targets the original NYU installation and is preserved as source evidence, not presented as a portable new deployment. See `finish_pack/SCHEDULER_REPAIR.md` and `finish_pack/VALIDATION.md` for details. No new HPC jobs were submitted when preparing this repository.
