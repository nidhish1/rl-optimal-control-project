#!/usr/bin/env bash
# Uses the persistent project interpreter on batch nodes; no activation needed.
set -euo pipefail
finish_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
unset PYTHONPATH PYTHONHOME
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
finish_python=''
for finish_candidate in "$HOME/DreamNav_Run/.venv/bin/python" python3 python; do
    if command -v "$finish_candidate" >/dev/null 2>&1 && \
       "$finish_candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
        finish_python="$(command -v "$finish_candidate")"
        break
    fi
done
if [[ -z "$finish_python" ]]; then
    printf 'DREAMNAV STOPPED: No usable Python 3.8+ is available in this CPU session.\n' >&2
    exit 2
fi
exec "$finish_python" "$finish_dir/launch.py" "$@"
