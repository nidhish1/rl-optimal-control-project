# Repository contents and merge decisions

This is an extract-in-place submission tree, not a Git clone. It contains no `.git` directory or Git history. Preserve the destination repository's existing `.git` directory and remote.

## Source layout

- **Repository root**: the complete supplied `DreamNav-source.zip`, including the original `dreamnav/`, root-level teammate scripts, tests, proposal, blocked-navigation report and evidence (`report/blocked-final/`, `report/zehao-evidence/`), and original saved runs. Only the root README and ignore configuration were extended. The original README is retained in `provenance/`.
- **`experiments/world_model_training/`**: the complete expanded source, tests, setup, historical phases, metadata and saved historical results from `DreamNav_Run.zip`, except the large recorded dataset files under `data/`. The differing core modules are kept together, rather than replacing the earlier core modules and breaking teammates' older scripts.
- **`experiments/world_model_training/runs/bptt-consistency/full/`** and **`runs/policy-quantization/full/`** within the extension: the original recovered HPC output from `DreamNav_recovered_results.zip`, retained byte-for-byte. Historical absolute paths are not rewritten. No new training or evaluation is implied.
- **`experiments/world_model_training/finish_pack/`**: the latest compatibility version of the parallel scheduler and separate static PTQ/QAT code, from `DreamNav_ParallelPack_Compatibility.zip`. All common files also match the recovered `finish_pack` copy. These are implementation and test records, not production static PTQ/QAT results.

## Included and omitted

All available source files in the supplied archives above are retained. The large raw `.npz` recorded datasets under the extended project's `data/` directory are not included. The original data manifests, trained model files, recorded evaluation trajectories, compact smoke data and experimental measurements are included. Use the documented data restoration helper with the original release archive if reproducing training. Live HPC job state, environment caches, temporary logs outside the scientific runs, and Git metadata are not imported. Archived status and collection metadata are retained for provenance. The repository does not reconstruct unprovided teammate source code: the separately mentioned online world-model implementation could not be identified as a separate code archive among the available files. Do not infer that the available team sources exhaust every teammate's independent contribution.

## How to submit

Extract the ZIP **contents** into the existing Git repository root (the directory containing `.git`). The ZIP has no enclosing repository folder. Review the resulting changes before committing. Do not run `git init` or replace the remote. From the existing clone:

```bash
git status --short
git add -A
git diff --cached --stat
git commit -m "Include DreamNav team code and completed critic-training study"
git push origin HEAD
```

This updates the checked-out branch using its existing Git remote. It does not assign individual authorship or recreate historical commits. The file provenance manifest records which supplied archive each file came from.
