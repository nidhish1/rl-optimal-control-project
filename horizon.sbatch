#!/usr/bin/env bash
#SBATCH --job-name=dreamnav-horizon
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
set -euo pipefail

# Submit from the checkout with the DreamNav Python environment activated.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
out=$(mktemp -d "runs/horizon-${SLURM_JOB_ID:-local}-XXXXXX")
echo "Results: $out"
export MPLBACKEND=Agg MPLCONFIGDIR="$out/matplotlib"
if [[ -f source-commit.txt ]]; then
    cp source-commit.txt "$out/commit.txt"
elif git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git rev-parse HEAD > "$out/commit.txt"
fi
sha256sum runs/world/world.pt > "$out/checkpoint.sha256"
hostname > "$out/hostname.txt"
python -m pip freeze > "$out/environment.txt"
args=(--controllers mpc --world runs/world/world.pt --scenario sparse --split test --seed 0
      --candidates 128 --elites 16 --iterations 4)
python -m dreamnav evaluate "${args[@]}" --horizon 10 --episodes 1 --output "$out/smoke"
for h in 5 10 20; do
    python -m dreamnav evaluate "${args[@]}" --horizon "$h" --episodes 30 --output "$out/H$h"
done

python - "$out" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
records = []
for horizon in (5, 10, 20):
    folder = root / f"H{horizon}"
    result = json.loads((folder / "summary.json").read_text())
    with (folder / "episodes.csv").open(newline="") as stream:
        episodes = list(csv.DictReader(stream))
    if [int(e["layout_id"]) for e in episodes] != list(range(2000000, 2000030)):
        raise ValueError(f"Unexpected maps for H={horizon}")
    if result["mpc_config"]["horizon"] != horizon:
        raise ValueError(f"Unexpected planner horizon for {folder}")
    records.append({"horizon": horizon, **result["controllers"]["mpc"]})
with (root / "comparison.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=records[0])
    writer.writeheader()
    writer.writerows(records)
print(json.dumps(records, indent=2))
PY
