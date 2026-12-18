#!/usr/bin/env bash
# Compatibility entry point. The ordered workflow checks setup and the GPU first.
set -euo pipefail
dreamnav_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
printf 'This entry point submits training only. After training completes, submit the separate CPU evaluation with:\n'
printf '  bash "%s/run.sh" submit-evaluate\n' "$dreamnav_root"
exec bash "$dreamnav_root/run.sh" submit-train
