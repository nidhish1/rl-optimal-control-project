"""Prepare the policy's training examples on a CPU before a GPU is allocated.

The cache stores the exact arrays produced by StartWindows. It changes neither
the examples nor their order. Loading rejects changes to data or preprocessing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


FORMAT = "dreamnav-start-windows-v1"
PREPROCESSING_FILES = ("dream.py", "data.py", "layouts.py", "route_subgoals.py", "config.py", "training_cache.py")


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def preprocessing_identity():
    root = Path(__file__).resolve().parent
    return {name: _sha(root / name) for name in PREPROCESSING_FILES}


def _data_identity(data):
    from .bptt_study import data_identity
    return data_identity(data)[0]


def load_windows(path, data, *, expected_data_hash=None):
    """Restore the same StartWindows interface, without rebuilding map routes."""
    from .dream import NAMES, StartWindows
    path = Path(path)
    manifest = path.with_suffix(".json")
    if not path.is_file() or not manifest.is_file():
        raise ValueError(f"Prepared training data is missing: {path}. Run the CPU setup stage first.")
    info = json.loads(manifest.read_text())
    if info.get("format") != FORMAT or info.get("cache_sha256") != _sha(path):
        raise ValueError("Prepared training data failed its file-identity check. Rebuild it on the CPU.")
    expected = expected_data_hash or _data_identity(data)
    if info.get("data_sha256") != expected:
        raise ValueError("Recorded training data changed after preparation. Rebuild the cache on the CPU.")
    if info.get("preprocessing_sha256") != preprocessing_identity():
        raise ValueError("Training-data preprocessing code changed. Rebuild the cache on the CPU.")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT or payload.get("data_sha256") != expected:
        raise ValueError("Prepared training data metadata does not match its manifest.")
    if payload.get("burn_in") != 5 or payload.get("subgoal") is not True:
        raise ValueError("This study requires five-step history and map-assisted training examples.")
    if payload.get("preprocessing_sha256") != info["preprocessing_sha256"]:
        raise ValueError("Prepared data preprocessing identity is inconsistent.")
    tensors = payload.get("arrays", {})
    if set(tensors) != set(NAMES) or not all(isinstance(t, torch.Tensor) and t.device.type == "cpu"
                                             for t in tensors.values()):
        raise ValueError("Prepared training data does not contain the expected CPU tensors.")
    windows = object.__new__(StartWindows)
    for name in NAMES:
        setattr(windows, name, tensors[name].numpy())
    windows.burn_in = payload["burn_in"]
    windows.subgoal = payload["subgoal"]
    if (len(windows.fed) != info.get("logged_transitions")
            or len(windows.starts) != info.get("eligible_starts")
            or windows.fed.ndim != 2 or windows.fed.shape[1] != 44
            or windows.actions.shape != (len(windows.fed), 4)):
        raise ValueError("Prepared training data has unexpected shapes or counts.")
    return windows


def prepare_windows(output, data):
    from .dream import NAMES, StartWindows
    output = Path(output)
    data = [Path(p) for p in data]
    data_hash = _data_identity(data)
    if output.is_file() and output.with_suffix(".json").is_file():
        try:
            windows = load_windows(output, data, expected_data_hash=data_hash)
        except (ValueError, OSError, RuntimeError, EOFError) as error:
            print(f"Existing prepared data needs rebuilding: {error}", flush=True)
        else:
            print(f"TRAINING_DATA_READY: {len(windows.fed)} recorded transitions; "
                  f"{len(windows.starts)} eligible starting states. Existing verified cache reused.", flush=True)
            return json.loads(output.with_suffix(".json").read_text())
    if output.exists() or output.with_suffix(".json").exists():
        backup = output.parent / f"previous-cache-{time.time_ns()}"
        backup.mkdir()
        for item in (output, output.with_suffix(".json")):
            if item.exists():
                item.rename(backup / item.name)
        print(f"Preserved the earlier cache in {backup}. Preparing a fresh copy on the CPU.", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    print("Preparing recorded flights and map routes on the CPU. No GPU is allocated for this stage.", flush=True)
    tick = time.perf_counter()
    identity = preprocessing_identity()
    windows = StartWindows(data, subgoal=True, burn_in=5)
    if not len(windows.starts):
        raise ValueError("No eligible training starting states were found.")
    if preprocessing_identity() != identity or _data_identity(data) != data_hash:
        raise ValueError("Source code or recorded flights changed during CPU preparation.")
    arrays = {name: torch.from_numpy(np.ascontiguousarray(getattr(windows, name))) for name in NAMES}
    payload = {"format": FORMAT, "data_sha256": data_hash, "preprocessing_sha256": identity,
               "burn_in": 5, "subgoal": True, "arrays": arrays}
    temporary = output.with_name(output.name + ".building")
    torch.save(payload, temporary)
    temporary.replace(output)
    info = {"format": FORMAT, "data_sha256": data_hash, "preprocessing_sha256": identity,
            "cache_sha256": _sha(output), "logged_transitions": len(windows.fed),
            "eligible_starts": len(windows.starts), "episode_count": int(windows.episode.max()) + 1,
            "source_directories": [str(p.resolve()) for p in data], "seconds": time.perf_counter() - tick,
            "note": "Exact StartWindows arrays prepared on CPU; original data order and training math unchanged."}
    manifest = output.with_suffix(".json")
    temp_manifest = manifest.with_name(manifest.name + ".building")
    temp_manifest.write_text(json.dumps(info, indent=2) + "\n")
    temp_manifest.replace(manifest)
    restored = load_windows(output, data, expected_data_hash=data_hash)
    for name in NAMES:
        if not np.array_equal(getattr(windows, name), getattr(restored, name), equal_nan=True):
            raise ValueError(f"Prepared training data roundtrip differs for {name}.")
    print(f"TRAINING_DATA_READY: {len(windows.fed)} recorded transitions; "
          f"{len(windows.starts)} eligible starting states. Saved {output}.", flush=True)
    return info


def main(argv=None):
    from .bptt_study import DEFAULT_DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="workflow/cache/start_windows.pt")
    parser.add_argument("--data", nargs="+", default=DEFAULT_DATA)
    args = parser.parse_args(argv)
    return prepare_windows(args.output, args.data)


if __name__ == "__main__":
    main()
