#!/usr/bin/env bash
# Compatibility worker. CPU evaluation must never follow training on a GPU job.
set -euo pipefail
dreamnav_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
study_root="${1:-runs/bptt-consistency/full}"
study_stage="${2:-all}"
if [[ "$study_root" != runs/bptt-consistency/full && "$study_root" != "$dreamnav_root/runs/bptt-consistency/full" ]]; then
  printf 'The ordered workflow uses %s/runs/bptt-consistency/full. The requested different folder was not changed.\n' "$dreamnav_root" >&2
  exit 2
fi
if [[ "$study_stage" == all ]]; then
  printf 'The all-in-one runner is retired because setup/evaluation use CPU and training uses GPU. Run these stages in order, waiting for each to complete:\n' >&2
  for stage in setup gpu-check train evaluate quantize; do
    printf '  bash "%s/run.sh" submit-%s\n' "$dreamnav_root" "$stage" >&2
  done
  printf 'Check progress with: bash "%s/run.sh" status\n' "$dreamnav_root" >&2
  exit 2
fi
if [[ "$study_stage" != train && "$study_stage" != evaluate ]]; then
  printf 'Stage must be train or evaluate. Use run.sh for the full ordered workflow.\n' >&2
  exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  printf 'This is a batch worker. Submit the stage from the CPU Jupyter terminal with: bash "%s/run.sh" submit-%s\n' "$dreamnav_root" "$study_stage" >&2
  exit 2
fi
exec bash "$dreamnav_root/run.sh" _run "$study_stage"
