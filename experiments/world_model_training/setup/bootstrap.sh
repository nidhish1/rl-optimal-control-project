#!/usr/bin/env bash
# Create the complete project-local environment on a CPU node.
# Safe to invoke from any folder; no pre-existing Python environment is used.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
profile=gpu
if [[ $# -gt 0 ]]; then
  if [[ $# -ne 2 || "$1" != --profile || ( "$2" != cpu && "$2" != gpu ) ]]; then
    printf 'Usage: bash %s --profile gpu|cpu\n' "$0" >&2
    exit 2
  fi
  profile="$2"
fi
cd "$project_root"
mkdir -p workflow logs/setup .tools .python .build .cache/uv
setup_log="$project_root/logs/setup/environment-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$setup_log") 2>&1
finish_setup() {
  setup_status=$?
  if [[ $setup_status -ne 0 ]]; then
    if [[ -x "$project_root/.venv/bin/python" && -f "$project_root/workflow/environment.json" ]]; then
      "$project_root/.venv/bin/python" "$project_root/setup/verify_environment.py" --failed --profile "$profile" --log "$setup_log" || true
    fi
    printf '\nEnvironment setup stopped with exit code %s. Full log: %s\n' "$setup_status" "$setup_log" >&2
  fi
}
trap finish_setup EXIT
printf 'Project folder: %s\nEnvironment profile: %s\nEnvironment log: %s\n' "$project_root" "$profile" "$setup_log"
printf 'This step downloads and installs software using CPUs. It does not allocate a GPU or start training.\n'
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  printf 'This environment definition is for the NYU Linux x86_64 nodes. Current system: %s %s\n' "$(uname -s)" "$(uname -m)" >&2
  exit 2
fi
for program in tar gcc g++ git getconf; do
  if ! command -v "$program" >/dev/null 2>&1; then
    printf 'Required system command is missing: %s. Setup has not started package installation.\n' "$program" >&2
    exit 2
  fi
done
glibc_version="$(getconf GNU_LIBC_VERSION | awk '{print $2}')"
if [[ "$(printf '%s\n' 2.28 "$glibc_version" | sort -V | head -1)" != 2.28 ]]; then
  printf 'This host has glibc %s; the pinned Linux wheels require glibc 2.28 or newer. Use a current Linux CPU session, not an old operating-system image.\n' "$glibc_version" >&2
  exit 2
fi
download() {
  if command -v curl >/dev/null 2>&1; then
    curl --fail --location --retry 3 --connect-timeout 30 "$1" --output "$2"
  elif command -v wget >/dev/null 2>&1; then
    wget --tries=3 --timeout=30 --output-document="$2" "$1"
  else
    printf 'Either curl or wget must be available to download the pinned Python installer.\n' >&2
    return 2
  fi
}
uv_path="$project_root/.tools/uv"
if [[ ! -x "$uv_path" ]] || [[ "$("$uv_path" --version | awk '{print $2}')" != 0.13.13 ]]; then
  download https://astral.sh/uv/0.13.13/install.sh "$project_root/.build/uv-0.13.13-installer.sh"
  UV_UNMANAGED_INSTALL="$project_root/.tools" sh "$project_root/.build/uv-0.13.13-installer.sh"
fi
if [[ ! -x "$uv_path" ]] || [[ "$("$uv_path" --version | awk '{print $2}')" != 0.13.13 ]]; then
  printf 'Pinned uv 0.13.13 was not installed at %s.\n' "$uv_path" >&2
  exit 2
fi
export UV_PYTHON_INSTALL_DIR="$project_root/.python"
export UV_CACHE_DIR="$project_root/.cache/uv"
export UV_LINK_MODE=copy
export UV_PYTHON_DOWNLOADS=automatic
# Prevent an unrelated old terminal environment from modifying interpreter lookup.
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
"$uv_path" python install 3.12.12 --no-bin
managed_python="$("$uv_path" python find --managed-python 3.12.12)"
if [[ -d "$project_root/.venv" && ! -x "$project_root/.venv/bin/python" ]]; then
  backup="$project_root/.venv.incomplete-$(date -u +%Y%m%dT%H%M%SZ)-$$"
  mv "$project_root/.venv" "$backup"
  printf 'Preserved an incomplete environment at %s\n' "$backup"
fi
if [[ ! -x "$project_root/.venv/bin/python" ]]; then
  "$uv_path" venv --python "$managed_python" "$project_root/.venv"
fi
project_python="$project_root/.venv/bin/python"
"$project_python" "$project_root/setup/verify_environment.py" --begin --profile "$profile" --log "$setup_log"
printf '\nInstalling the pinned shared Python packages.\n'
# --no-deps avoids the shared list's stable-baselines3 requirement pulling an
# arbitrary default CUDA build before the explicitly selected torch install.
"$uv_path" pip install --python "$project_python" --no-deps -r "$project_root/setup/requirements-linux.txt"
if [[ "$profile" == gpu ]]; then
  torch_package='torch==2.14.0+cu126'
  torch_index=https://download.pytorch.org/whl/cu126
else
  torch_package='torch==2.14.0+cpu'
  torch_index=https://download.pytorch.org/whl/cpu
fi
printf '\nInstalling %s from %s.\n' "$torch_package" "$torch_index"
"$uv_path" pip install --python "$project_python" "$torch_package" --index-url "$torch_index"
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
"$project_python" "$project_root/setup/build_pybullet.py" --uv "$uv_path" --jobs 4
printf '\nInstalling the exact drone simulator source and the editable project.\n'
"$uv_path" pip install --python "$project_python" --no-deps 'gym-pybullet-drones @ git+https://github.com/learnsyslab/gym-pybullet-drones.git@781e4340fd1a83d643ae8f874b9ec0172d0a99d3'
"$uv_path" pip install --python "$project_python" --no-deps -e "$project_root"
"$uv_path" pip check --python "$project_python"
"$project_python" "$project_root/setup/verify_environment.py" --profile "$profile" --log "$setup_log"
printf '\nEnvironment ready: %s\n' "$project_root/.venv/bin/python"
printf 'Readiness record: %s\n' "$project_root/workflow/environment.json"
printf 'A new terminal can use this environment directly. Activation is not required.\n'
