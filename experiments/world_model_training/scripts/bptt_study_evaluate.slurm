#!/usr/bin/env bash
# Legacy worker. Prefer: bash "$HOME/DreamNav_Run/run.sh" submit-evaluate
#SBATCH --job-name=dreamnav-bptt-eval
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=16:00:00
#SBATCH --output=dreamnav-bptt-eval-%j.log
set -euo pipefail
dreamnav_root="${DREAMNAV_PROJECT_ROOT:-$HOME/DreamNav_Run}"
if [[ ! -f "$dreamnav_root/run.sh" || ! -x "$dreamnav_root/.venv/bin/python" ]]; then
  printf 'The prepared project is missing at %s. Run its run.sh submit-setup command from the CPU Jupyter terminal first.\n' "$dreamnav_root" >&2
  exit 2
fi
exec bash "$dreamnav_root/run.sh" _run evaluate
