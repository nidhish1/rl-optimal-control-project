#!/usr/bin/env bash
#SBATCH --job-name=dreamnav-blocked
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="results/$SLURM_JOB_ID"
mkdir -p "$out"
if [[ -s archive.path ]]; then
    archive=$(cat archive.path)
    runtime=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-$PWD}}/dreamnav-env.XXXXXXXX")
    trap 'rm -rf -- "$runtime"' EXIT
    echo "Restoring $archive to $runtime"
    tar --no-same-owner -xf "$archive" -C "$runtime"
elif [[ -s environment-root.path ]]; then
    runtime=$(cat environment-root.path)
fi
if [[ -n ${runtime:-} ]]; then
    python3 select_runtime.py "$runtime" > "$out/runtime.sh"
    source "$out/runtime.sh"
else
    python=$(command -v python)
fi
export MPLCONFIGDIR="$PWD/$out/mpl"
sha256sum runs/world/world.pt runs/ppo/{ppo.zip,training.json,vecnormalize.pkl} > "$out/checkpoints.sha256"
if [[ ${1:-} == h5 ]]; then
    "$python" compare_blocked_h5.py "$(cat reference.path)" "$out"
    exit
fi
if [[ ${1:-} == rejections ]]; then
    "$python" trace_rejections.py "$(cat reference.path)" "$out"
    exit
fi
if [[ ${1:-} == timeouts ]]; then
    "$python" diagnose_mpc.py "$(cat reference.path)" "$out" --head-timeouts
    exit
fi
if [[ ${1:-} == head ]]; then
    "$python" train_collision_head.py "$(cat reference.path)" "$out"
    exit
fi
if [[ ${1:-} == impact ]]; then
    "$python" impact_replay.py "$(cat reference.path)" "$out"
    exit
fi
if [[ ${1:-} == adapt ]]; then
    "$python" adapt_world.py "$out"
    exit
fi
if [[ ${1:-} == diagnose ]]; then
    "$python" diagnose_mpc.py "$(cat reference.path)" "$out"
    exit
fi
args=(--controllers guided mpc ppo --world runs/world/world.pt --ppo runs/ppo/ppo.zip --horizon 10)
for seed in 0 1 2; do
    "$python" -m dreamnav evaluate "${args[@]}" --scenario blocked --split val --seed "$seed" --episodes 1 --output "$out/pilot-$seed"
done
for scenario in sparse blocked; do
    "$python" -m dreamnav evaluate "${args[@]}" --scenario "$scenario" --split test --seed 0 --episodes 30 --output "$out/$scenario"
done
"$python" experiment_report.py blocked "$out"
