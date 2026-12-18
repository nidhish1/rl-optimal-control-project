#!/usr/bin/env bash
# Legacy worker. Prefer: bash "$HOME/DreamNav_Run/run.sh" submit-train
# The account/partition below come from the supplied course HPC instructions.
#SBATCH --job-name=dreamnav-bptt
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=dreamnav-bptt-%j.log
set -euo pipefail
dreamnav_root="${DREAMNAV_PROJECT_ROOT:-$HOME/DreamNav_Run}"
if [[ ! -f "$dreamnav_root/run.sh" || ! -x "$dreamnav_root/.venv/bin/python" ]]; then
  printf 'The prepared project is missing at %s. Run its run.sh submit-setup command from the CPU Jupyter terminal first.\n' "$dreamnav_root" >&2
  exit 2
fi
exec bash "$dreamnav_root/run.sh" _run train
