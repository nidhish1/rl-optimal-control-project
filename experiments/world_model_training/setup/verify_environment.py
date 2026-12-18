#!/usr/bin/env python3
"""Record environment setup and verify the actual simulator before marking it ready."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import traceback


def recipe_hash(root):
    names = ("setup/bootstrap.sh", "setup/environment.json", "setup/requirements-linux.txt",
             "setup/build_pybullet.py", "setup/verify_environment.py", "pyproject.toml")
    value = hashlib.sha256()
    for name in names:
        value.update(name.encode() + b"\0" + (root / name).read_bytes() + b"\0")
    return value.hexdigest()


def interpreter_identity(root):
    expected = root / ".venv"
    if sys.version_info[:3] != (3, 12, 12):
        raise ValueError(f"Expected the managed Python 3.12.12; running {platform.python_version()} at {sys.executable}.")
    if Path(sys.prefix).resolve() != expected.resolve():
        raise ValueError(f"Expected the project environment {expected}; Python is using {sys.prefix}.")
    if not Path(sys.base_prefix).resolve().is_relative_to((root / ".python").resolve()):
        raise ValueError("The existing .venv points outside this project's managed Python directory. "
                         "It is an old environment, not the fresh environment created by this setup.")
    return {"python_version": platform.python_version(), "python_path": str(expected / "bin/python"),
            "python_base": sys.base_prefix, "project_root": str(root)}


def write(path, value):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_runtime(root, profile):
    import gymnasium
    import gym_pybullet_drones
    import matplotlib
    import numpy as np
    import pybullet
    import scipy
    import stable_baselines3
    import torch
    import transforms3d

    expected = "2.14.0+cu126" if profile == "gpu" else "2.14.0+cpu"
    if str(torch.__version__) != expected:
        raise ValueError(f"Expected torch {expected}, found {torch.__version__}.")
    torch.set_num_threads(1)
    if not torch.equal(torch.ones(2, 2) @ torch.ones(2, 2), torch.full((2, 2), 2.0)):
        raise ValueError("CPU tensor calculation failed.")
    from dreamnav.config import EnvConfig
    from dreamnav.env import DreamNavEnv
    from dreamnav.model import load_world_model
    checkpoint = root / "runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt"
    model, _ = load_world_model(checkpoint, "cpu")
    env = DreamNavEnv(EnvConfig(scenario="empty", max_steps=3))
    try:
        obs, _ = env.reset(seed=0)
        for _ in range(3):
            obs, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
        if not np.isfinite(obs).all() or not truncated:
            raise ValueError("The three-step physics check did not finish normally.")
        with torch.inference_mode():
            predicted, collision, _ = model.step(torch.as_tensor(obs)[None], torch.zeros(1, 4))
        if not torch.isfinite(predicted).all() or not torch.isfinite(collision).all():
            raise ValueError("The supplied prediction network did not produce finite predictions.")
    finally:
        env.close()
    versions = {distribution.metadata["Name"]: distribution.version
                for distribution in importlib.metadata.distributions()
                if distribution.metadata.get("Name")}
    return {"torch_version": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "cuda_available_during_cpu_setup": bool(torch.cuda.is_available()),
            "gpu_execution_verified": False,
            "checks": ["required_imports", "cpu_tensor_calculation", "three_physics_steps",
                       "supplied_prediction_checkpoint_load_and_prediction"],
            "dependency_versions": dict(sorted(versions.items(), key=lambda item: item[0].lower()))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--begin", action="store_true")
    parser.add_argument("--failed", action="store_true", help="Record a failed earlier installation command without importing packages.")
    parser.add_argument("--profile", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    state = root / "workflow/environment.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema_version": 1, "status": "installing", "profile": args.profile,
              "updated_utc": datetime.now(timezone.utc).isoformat(),
              "log": str(Path(args.log).resolve()), "recipe_sha256": recipe_hash(root),
              "platform": platform.platform(), "machine": platform.machine()}
    if args.failed:
        if state.exists():
            record.update(json.loads(state.read_text()))
        record.update(status="failed", log=str(Path(args.log).resolve()),
                      updated_utc=datetime.now(timezone.utc).isoformat())
        record.setdefault("error", "An environment installation command failed. Read the saved setup log for the exact error.")
        write(state, record)
        return
    try:
        record.update(interpreter_identity(root))
        write(state, record)
        if args.begin:
            print(f"Using fresh project Python: {record['python_path']}", flush=True)
            return
        record.update(verify_runtime(root, args.profile))
        record["status"] = "ready"
        write(state, record)
        print("ENVIRONMENT READY: imports, CPU calculation, physics, and checkpoint loading passed.", flush=True)
        print("GPU execution will be checked later by the short GPU job; no GPU was needed for setup.", flush=True)
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
        write(state, record)
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
