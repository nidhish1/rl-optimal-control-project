"""Select and validate an unpacked DreamNav Python runtime on the compute node."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def candidates(root):
    libraries = []
    for folder, dirs, files in os.walk(root):
        path = Path(folder)
        if path.name == "bin":
            for name in ("python", "python3.12", "python3"):
                if name in files and os.access(path / name, os.X_OK):
                    yield str(path / name), None
                    break
        if "torch" in dirs and (path / "torch/__init__.py").is_file():
            libraries.append(path)
            dirs.clear()
    # Some archives store only installed packages or have nonportable venv symlinks.
    python = shutil.which("python3.12")
    if python:
        for library in libraries:
            yield python, str(library)


def select(root):
    probe = ("import sys, torch, pybullet, gym_pybullet_drones, stable_baselines3; "
             "from dreamnav.env import DreamNavEnv; from dreamnav.evaluate import Controller; "
             "assert sys.version_info[:2] == (3, 12), sys.version")
    for executable, library in candidates(root):
        env = dict(os.environ, PYTHONNOUSERSITE="1")
        if library:
            env["PYTHONPATH"] = library + os.pathsep + env.get("PYTHONPATH", "")
        print(f"Checking {executable}, package directory {library}", file=sys.stderr)
        try:
            # Keep stdout reserved for the shell variables consumed by blocked.sbatch.
            check = subprocess.run([executable, "-c", probe], env=env, stdout=sys.stderr)
        except OSError as error:
            print(error, file=sys.stderr)
            continue
        if check.returncode == 0:
            print("export PYTHONNOUSERSITE=1")
            if library:
                print("export PYTHONPATH=" + shlex.quote(env["PYTHONPATH"]))
            print("python=" + shlex.quote(executable))
            return
    entries = ", ".join(sorted(p.name for p in root.iterdir())[:30])
    raise SystemExit(f"No usable Python 3.12 runtime under {root}. Top-level entries: {entries}")


if __name__ == "__main__":
    select(Path(sys.argv[1]))
