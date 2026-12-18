"""Read-only checks of the specific existing release and scientific run settings.

This code lives outside dreamnav/*.py: adding it cannot alter source_identity()
or invalidate a training checkpoint. No imported project code is executed here.
"""
import hashlib
import json
from pathlib import Path
import time

VARIANTS = ("legacy", "conditional", "weighted", "conditional_weighted")
SEEDS = (0, 1, 2)
GRID = (0, 250, 500, 1000, 2000, 4000, 8000, 12000, 18000)
FULL = Path("runs/bptt-consistency/full")


class AuditError(RuntimeError):
    pass


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    # The old writer is not atomic. Give a currently written small JSON file
    # a bounded chance to finish before describing it as incomplete.
    for attempt in range(3):
        try:
            return json.loads(Path(path).read_text())
        except (json.JSONDecodeError, OSError):
            if attempt == 2:
                raise
            time.sleep(0.1)


def require_regular(path, root):
    path, root = Path(path), Path(root).resolve()
    try:
        path.resolve().relative_to(root)
    except ValueError:
        raise AuditError("Required project file resolves outside the project: " + str(path))
    if path.is_symlink() or not path.is_file():
        raise AuditError("Required project file is missing or is a link: " + str(path))


def source_contract(root):
    root = Path(root).resolve()
    contract = read_json(Path(__file__).with_name("baseline_contract.json"))
    checked = {}
    for name, expected in contract["files"].items():
        path = root / name
        require_regular(path, root)
        actual = file_hash(path)
        if actual != expected:
            raise AuditError("Installed source differs from the tested release: {}. "
                             "Existing files were preserved; no source replacement is allowed.".format(name))
        checked[name] = actual
    actual_python = {p.name for p in (root / "dreamnav").glob("*.py")}
    expected_python = {Path(p).name for p in checked if p.startswith("dreamnav/")}
    if actual_python != expected_python:
        raise AuditError("The dreamnav Python source list changed; resuming the old study would change its identity.")
    rows = [{"name": p.name, "sha256": checked["dreamnav/" + p.name]}
            for p in sorted((root / "dreamnav").glob("*.py"))]
    identity = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return contract, checked, identity


def audit_project(project):
    """Return an audit record, raising only for a demonstrated incompatible input.

    Missing stage outputs are expected before those stages run. A partially
    written run.json is recorded for recovery and never modified by this check.
    """
    root = Path(project).expanduser().resolve()
    if not root.is_dir():
        raise AuditError("Existing DreamNav project was not found at " + str(root))
    contract, checked, source_id = source_contract(root)
    manifest = read_json(root / "bundle_manifest.json")
    if manifest.get("bundle_id") != contract["bundle_id"]:
        raise AuditError("The project bundle identifies a different release.")
    counts = {}
    for name, expected in contract["training_episode_counts"].items():
        directory = root / name
        count = sum(1 for p in directory.glob("episode-*.npz") if p.is_file() and not p.is_symlink())
        if count != expected:
            raise AuditError("Training recording count mismatch in {}: {} instead of {}.".format(name, count, expected))
        counts[name] = count
    environment_path = root / "workflow/environment.json"
    if environment_path.is_file():
        environment = read_json(environment_path)
        if environment.get("project_root") not in (None, str(root)):
            raise AuditError("The installed environment belongs to a different project location.")
    world_path = root / contract["world_checkpoint"]
    require_regular(world_path, root)
    world_hash = file_hash(world_path)
    if world_hash != contract["world_sha256"]:
        raise AuditError("The frozen GRU checkpoint differs from the supplied study.")
    runs, warnings, initial = [], [], {}
    runtime_reference = None
    environment_reference = None
    data_hash = None
    for seed in SEEDS:
        for variant in VARIANTS:
            directory = root / FULL / variant / ("seed" + str(seed))
            meta_path = directory / "run.json"
            if not meta_path.exists():
                runs.append({"variant": variant, "seed": seed, "status": "not started"})
                continue
            try:
                meta = read_json(meta_path)
            except (ValueError, OSError) as exc:
                warnings.append("Incomplete run metadata {}: {}".format(meta_path.relative_to(root), exc))
                runs.append({"variant": variant, "seed": seed, "status": "metadata incomplete"})
                continue
            expected = {"variant": variant, "seed": seed, "iterations": 18000,
                        "n": 1024, "horizon": 16, "gamma": 0.99, "lam": 0.95,
                        "scenario": "challenge", "subgoal": True,
                        "device": "cuda", "threads": 8, "actor_lr": 0.0003, "critic_lr": 0.0003,
                        "critic_epochs": 5, "critic_minibatches": 4, "resume_every": 250,
                        "source_sha256": source_id, "world_sha256": world_hash,
                        "checkpoint_iterations": list(GRID)}
            for name, wanted in expected.items():
                if meta.get(name) != wanted:
                    raise AuditError("Study setting mismatch in {}: {} is {!r}, expected {!r}.".format(
                        meta_path.relative_to(root), name, meta.get(name), wanted))
            ih = meta.get("initial_parameters_sha256")
            if not isinstance(ih, str) or len(ih) != 64:
                raise AuditError("Missing initial-parameter identity: " + str(meta_path))
            if seed in initial and initial[seed] != ih:
                raise AuditError("Initial parameters differ between variants for seed " + str(seed))
            initial[seed] = ih
            dh = meta.get("data_sha256")
            if not isinstance(dh, str) or len(dh) != 64 or (data_hash is not None and data_hash != dh):
                raise AuditError("Training-data identity differs or is missing in " + str(meta_path))
            data_hash = dh
            runtime = meta.get("runtime")
            env_config = meta.get("env_config")
            if not isinstance(runtime, dict) or not all(runtime.get(k) for k in ("python", "torch", "numpy")):
                raise AuditError("Missing recorded training runtime: " + str(meta_path))
            if runtime_reference is not None and runtime_reference != runtime:
                raise AuditError("Training runtime differs between arms; original freeze would reject this comparison.")
            runtime_reference = runtime
            if not isinstance(env_config, dict) or env_config.get("max_steps") != 600:
                raise AuditError("The corrected-math study requires the unchanged 600-step environment.")
            if environment_reference is not None and environment_reference != env_config:
                raise AuditError("Environment settings differ between study arms.")
            environment_reference = env_config
            runs.append({"variant": variant, "seed": seed,
                         "status": "reported complete" if meta.get("complete") else "incomplete",
                         "run_sha256": file_hash(meta_path)})
    return {"schema_version": 1, "project_root": str(root), "bundle_id": contract["bundle_id"],
            "source_sha256": source_id, "source_files": checked, "world_sha256": world_hash,
            "training_episode_counts": counts, "recorded_training_data_sha256": data_hash,
            "runs": runs, "warnings": warnings,
            "note": "Read-only identity audit; not a completion claim or full checkpoint validation."}
