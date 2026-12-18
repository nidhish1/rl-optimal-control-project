#!/usr/bin/env bash
# The single entry point. It works from any folder and never needs activation.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# An unrelated notebook or old activated environment must not inject modules.
unset PYTHONPATH PYTHONHOME
case "${1:-}:${2:-}" in
  submit-*:*|status:*|logs:*|--help:*|-h:*|:|_run:setup)
    runner_python=""
    for name in python3 python; do
      if command -v "$name" >/dev/null 2>&1 && "$name" -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>/dev/null; then
        runner_python="$(command -v "$name")"
        break
      fi
    done
    if [[ -z "$runner_python" ]]; then
      printf 'The Jupyter terminal needs a host Python 3.8 or newer to submit setup. Neither python3 nor python provides it.\n' >&2
      exit 2
    fi
    ;;
  *)
    runner_python="$project_root/.venv/bin/python"
    if [[ ! -x "$runner_python" ]]; then
      printf 'The project environment is not ready. Run: bash "%s/run.sh" submit-setup\n' "$project_root" >&2
      exit 2
    fi
    ;;
esac
exec "$runner_python" "$project_root/scripts/experiment.py" "$@"
