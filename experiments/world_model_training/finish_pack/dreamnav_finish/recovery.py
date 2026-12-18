"""Validate recovery checkpoints and repair only unsaved CSV tails.

Called inside a newly managed training job, before the original worker starts.
It never edits project source, optimizer state, saved policy parameters, or
frozen evidence. Every CSV changed here has its exact previous bytes preserved.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time

from .audit import FULL, GRID, SEEDS, VARIANTS, audit_project, file_hash


class RecoveryError(RuntimeError):
    pass


def atomic_bytes(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".finish-writing-" + str(os.getpid()))
    with temporary.open("xb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def validate_csv_prefix(raw, columns, saved_iteration, n=1024, horizon=16):
    """Return exactly the validated saved rows; ignore an arbitrary unsaved tail.

    A partial integer such as '2' at the end of row 251 must never be mistaken
    for saved iteration 2. Check row position, rather than filtering by integer.
    """
    if type(saved_iteration) is not int or not 0 <= saved_iteration <= 18000:
        raise RecoveryError("Invalid iteration in the actual recovery checkpoint.")
    lines = raw.splitlines(keepends=True)
    if len(lines) < saved_iteration + 1:
        raise RecoveryError("Training CSV is missing rows already included in the saved checkpoint.")
    try:
        header = next(csv.reader([lines[0].decode("utf-8")], strict=True))
    except (ValueError, UnicodeError, csv.Error, StopIteration, IndexError) as error:
        raise RecoveryError("Training CSV header is unreadable.") from error
    if header != list(columns):
        raise RecoveryError("Training CSV header does not match the original trainer.")
    prefix = [lines[0]]
    for iteration, raw_line in enumerate(lines[1:saved_iteration + 1], 1):
        if not raw_line.endswith((b"\n", b"\r")):
            raise RecoveryError("Saved training CSV row {} is incomplete.".format(iteration))
        try:
            row = next(csv.reader([raw_line.decode("utf-8")], strict=True))
            if len(row) != len(columns) or int(row[0]) != iteration:
                raise ValueError("wrong row number or field count")
            if int(row[1]) != iteration * n * horizon:
                raise ValueError("wrong imagined transition count")
            if not all(math.isfinite(float(value)) for value in row):
                raise ValueError("nonfinite value")
        except (ValueError, UnicodeError, csv.Error, StopIteration) as error:
            raise RecoveryError("Saved training CSV row {} is invalid: {}".format(iteration, error)) from error
        prefix.append(raw_line)
    return b"".join(prefix)


def _finite_tensors(value, torch):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(_finite_tensors(v, torch) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_tensors(v, torch) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def validate_policy(path, torch, PolicyMLP):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "policy_quantization_format" in payload:
        raise RecoveryError("Expected an original FP32 policy: " + str(path))
    model = PolicyMLP()
    model.load_state_dict(payload["policy"], strict=True)
    mean, std = payload["mean"], payload["std"]
    clip = payload["clip"]
    if (mean.shape != (44,) or std.shape != (44,) or not bool((std > 0).all())
            or not math.isfinite(float(clip)) or clip <= 0 or not _finite_tensors(payload, torch)):
        raise RecoveryError("Invalid or nonfinite policy/normalization: " + str(path))
    with torch.no_grad():
        prediction = model(torch.zeros(2, 44))
    if prediction.shape != (2, 4) or not bool(torch.isfinite(prediction).all()):
        raise RecoveryError("Saved policy cannot produce finite four-command actions: " + str(path))
    return payload


def validate_grid(directory, record, saved_iteration, torch, PolicyMLP):
    """Older scientific checkpoints cannot be recreated from a later optimizer."""
    validated = []
    for update in GRID:
        if update > saved_iteration:
            break
        checkpoint = directory / ("ckpt-i{:06d}".format(update))
        policy_path, metadata_path = checkpoint / "policy.pt", checkpoint / "training.json"
        if not policy_path.is_file() or not metadata_path.is_file():
            raise RecoveryError("A checkpoint at/before saved update {} is missing: {}. "
                                "It cannot be silently reconstructed from a later state.".format(saved_iteration, checkpoint))
        validate_policy(policy_path, torch, PolicyMLP)
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("variant") != record["variant"] or metadata.get("seed") != record["seed"]:
            raise RecoveryError("Checkpoint variant/seed identity differs: " + str(checkpoint))
        for key in ("source_sha256", "world_sha256", "data_sha256", "initial_parameters_sha256"):
            if metadata.get(key) != record.get(key):
                raise RecoveryError("Checkpoint identity differs for {} in {}".format(key, checkpoint))
        _validate_training_metadata(metadata, record, update, checkpoint)
        validated.append(str(checkpoint))
    if record.get("complete"):
        final_path = directory / "ckpt-final/policy.pt"
        final = validate_policy(final_path, torch, PolicyMLP)
        if record.get("final_policy_sha256") != file_hash(final_path):
            raise RecoveryError("Completed final policy no longer matches its recorded checksum: " + str(final_path))
        final_meta = json.loads((directory / "ckpt-final/training.json").read_text())
        _validate_training_metadata(final_meta, record, 18000, directory / "ckpt-final")
        for key in ("source_sha256", "world_sha256", "data_sha256", "initial_parameters_sha256", "variant", "seed"):
            if final_meta.get(key) != record.get(key):
                raise RecoveryError("Final policy metadata identity differs: " + str(directory))
        last = torch.load(directory / "ckpt-i018000/policy.pt", map_location="cpu", weights_only=True)
        if (set(final["policy"]) != set(last["policy"]) or
                any(not torch.equal(final["policy"][key], last["policy"][key]) for key in final["policy"]) or
                not torch.equal(final["mean"], last["mean"]) or not torch.equal(final["std"], last["std"]) or
                final["clip"] != last["clip"]):
            raise RecoveryError("Final and update-18000 policies do not describe the same model: " + str(directory))
        if file_hash(final_path) != file_hash(directory / "ckpt-i018000/policy.pt"):
            raise RecoveryError("Final and update-18000 policy bytes differ; original evaluator requires an exact alias.")
    return validated


def _validate_training_metadata(metadata, record, iteration, checkpoint):
    if metadata.get("env_config") != record.get("env_config"):
        raise RecoveryError("Checkpoint environment settings differ from its training run: " + str(checkpoint))
    expected = {"n": record["n"], "horizon": record["horizon"], "gamma": record["gamma"],
                "lam": record["lam"], "learning_rate": record["actor_lr"],
                "device": record["device"], "threads": record["threads"],
                "iterations": iteration, "variant": record["variant"]}
    if metadata.get("bptt") != expected:
        raise RecoveryError("Checkpoint BPTT settings differ from its declared run: " + str(checkpoint))
    transitions = iteration * record["n"] * record["horizon"]
    if (metadata.get("imagined_transitions") != transitions or
            metadata.get("train_transitions") != transitions or metadata.get("sim_transitions") != 0):
        raise RecoveryError("Checkpoint transition accounting differs from its training update: " + str(checkpoint))


def _validate_adam(saved, model, learning_rate, torch, iteration, actor=False, weighted=False):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.95))
    optimizer.load_state_dict(saved)
    steps = []
    for group in optimizer.param_groups:
        if group["lr"] != learning_rate or tuple(group["betas"]) != (0.9, 0.95):
            raise RecoveryError("Recovery optimizer hyperparameters differ from the original trainer.")
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            if not state:
                if iteration > 0:
                    raise RecoveryError("Trained recovery is missing Adam moments; resetting optimizer history is not a resume.")
                continue
            if not {"step", "exp_avg", "exp_avg_sq"}.issubset(state):
                raise RecoveryError("Saved Adam state is missing optimizer moments.")
            if any(state[key].shape != parameter.shape for key in ("exp_avg", "exp_avg_sq")):
                raise RecoveryError("Saved Adam moment shapes differ from their parameters.")
            if float(state["step"]) < 0 or not math.isfinite(float(state["step"])):
                raise RecoveryError("Saved Adam step is invalid.")
            steps.append(float(state["step"]))
    if steps:
        if len(set(steps)) != 1 or steps[0] != int(steps[0]):
            raise RecoveryError("Adam step counts differ between model parameters.")
        lower, upper = ((iteration, iteration) if actor else
                        ((5 * iteration, 20 * iteration) if weighted else (20 * iteration, 20 * iteration)))
        if not lower <= steps[0] <= upper:
            raise RecoveryError("Adam step count is inconsistent with the saved training iteration.")


def validate_recovery_state(state, record, torch, PolicyMLP, CriticMLP):
    needed = {"iteration", "policy", "critic", "policy_optimizer", "critic_optimizer", "generator_rng",
              "torch_rng", "cuda_rng", "training_seconds", "setup_seconds", "rollout_seconds",
              "update_seconds", "checkpoint_seconds", "actor_loss", "critic_loss"}
    if not isinstance(state, dict) or not needed.issubset(state) or not _finite_tensors(state, torch):
        raise RecoveryError("Saved optimizer/recovery state is invalid.")
    iteration = state["iteration"]
    if type(iteration) is not int or not 0 <= iteration <= 18000:
        raise RecoveryError("Invalid saved iteration.")
    policy, critic = PolicyMLP(), CriticMLP()
    policy.load_state_dict(state["policy"], strict=True)
    critic.load_state_dict(state["critic"], strict=True)
    _validate_adam(state["policy_optimizer"], policy, record["actor_lr"], torch, iteration, actor=True)
    _validate_adam(state["critic_optimizer"], critic, record["critic_lr"], torch, iteration,
                   weighted=record["variant"] in ("weighted", "conditional_weighted"))
    torch.Generator().set_state(state["generator_rng"].cpu())
    torch.Generator().set_state(state["torch_rng"].cpu())
    cuda = state["cuda_rng"]
    if record["device"].startswith("cuda"):
        if not isinstance(cuda, list) or not cuda:
            raise RecoveryError("CUDA training recovery has no saved CUDA random-generator state.")
        if any(not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or value.ndim != 1
               or value.numel() < 8 for value in cuda):
            raise RecoveryError("Saved CUDA random-generator state is malformed.")
        if torch.cuda.is_available():
            if len(cuda) != torch.cuda.device_count():
                raise RecoveryError("Visible GPU count differs from the saved random-generator states.")
            for index, value in enumerate(cuda):
                torch.Generator(device="cuda:" + str(index)).set_state(value.cpu())
    elif cuda:
        raise RecoveryError("CPU recovery unexpectedly contains CUDA random states.")
    return iteration


def validate_runtime(record, torch):
    import numpy as np
    current = {"python": platform.python_version(), "torch": str(torch.__version__),
               "numpy": np.__version__, "platform": platform.platform()}
    saved = record.get("runtime", {})
    if record["device"].startswith("cuda") and torch.cuda.is_available():
        current["device"] = torch.cuda.get_device_name(0)
    for key, value in current.items():
        if saved.get(key) != value:
            raise RecoveryError("Installed {} differs from the saved training runtime: {!r} versus {!r}.".format(
                key, value, saved.get(key)))


def repair_training(project, check_only=False, only=None, skip_audit=False):
    root = Path(project).resolve()
    if not skip_audit:
        audit_project(root)
    sys.path.insert(0, str(root))
    import torch
    from dreamnav.policy import PolicyMLP, CriticMLP
    from dreamnav.bptt_study import LOG_COLUMNS

    torch.set_num_threads(1)
    frozen = (root / FULL / "frozen_study.json").exists()
    records, operations = [], []
    for seed in SEEDS:
        for variant in VARIANTS:
            if only is not None and (variant, seed) not in only:
                continue
            directory = root / FULL / variant / ("seed" + str(seed))
            metadata = directory / "run.json"
            if not metadata.is_file():
                continue
            try:
                record = json.loads(metadata.read_text())
            except (ValueError, OSError) as error:
                raise RecoveryError("Run metadata is incomplete: {}. Preserved; inspect the saved state before restarting.".format(metadata)) from error
            if record.get("complete"):
                validate_grid(directory, record, 18000, torch, PolicyMLP)
                records.append({"variant": variant, "seed": seed, "complete": True,
                                "checkpoints_verified": True})
                continue
            if frozen:
                raise RecoveryError("An incomplete run exists in a frozen study. No recovery edits are allowed.")
            state_path = directory / "trainer_state.pt"
            if not state_path.is_file():
                records.append({"variant": variant, "seed": seed, "complete": False,
                                "recovery": "no saved state; original runner preserves directory and restarts from original seed"})
                continue
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            validate_runtime(record, torch)
            iteration = validate_recovery_state(state, record, torch, PolicyMLP, CriticMLP)
            validate_grid(directory, record, iteration, torch, PolicyMLP)
            csv_path = directory / "rollouts.csv"
            original = csv_path.read_bytes()
            saved_prefix = validate_csv_prefix(original, LOG_COLUMNS, iteration, record["n"], record["horizon"])
            row = {"variant": variant, "seed": seed, "complete": False, "saved_update": iteration,
                   "recovery_state_sha256": file_hash(state_path), "csv_tail_needs_trim": original != saved_prefix}
            records.append(row)
            if original != saved_prefix:
                operations.append((csv_path, original, saved_prefix, row))
    # Validate every run before any modification: an error cannot leave half
    # the run matrix repaired while another member is incompatible.
    if operations and not check_only:
        backup = root / "workflow/finish-recovery" / (str(time.time_ns()) + "-" + str(os.getpid()))
        backup.mkdir(parents=True, exist_ok=False)
        for path, original, prefix, row in operations:
            relative = path.relative_to(root)
            saved = backup / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(original)
            if path.read_bytes() != original:
                raise RecoveryError("Training CSV changed while checking; another writer is active: " + str(path))
            atomic_bytes(path, prefix)
            row.update(csv_backup=str(saved), removed_bytes=len(original) - len(prefix),
                       saved_prefix_sha256=hashlib.sha256(prefix).hexdigest())
            print("Recovered {} at saved update {}; original log preserved at {}".format(relative, row["saved_update"], saved), flush=True)
        atomic_json(backup / "recovery.json", {"schema_version": 1, "runs": records,
                    "reason": "Preserve only exactly validated rows covered by trainer_state.pt; no model state changed."})
    print("Training checkpoint validation passed; {} CSV tail(s) {}.".format(
        len(operations), "need repair (read-only)" if check_only else "repaired"), flush=True)
    return {"runs": records, "repaired_csvs": len(operations) if not check_only else 0, "check_only": check_only}


def repair_empty_evaluations(project, check_only=False):
    """Preserve only directories killed between mkdir and first spec commit.

    A directory with actual flights but no valid spec requires investigation.
    Development evidence is immutable after freeze. Confirmation initialization
    artifacts can be preserved because no completed result has been created.
    """
    root = Path(project).resolve()
    study = root / FULL
    frozen = (study / "frozen_study.json").exists()
    operations = []
    for kind in ("development", "confirmation"):
        parent = study / "evaluation" / kind
        if not parent.is_dir() or (kind == "development" and frozen):
            continue
        # Paths are evaluation/kind/variant/seedN/<checkpoint-or-kind>.
        for variant in VARIANTS:
            for seed in SEEDS:
                seed_dir = parent / variant / ("seed" + str(seed))
                if not seed_dir.is_dir():
                    continue
                for directory in seed_dir.iterdir():
                    if not directory.is_dir() or directory.is_symlink() or ".incomplete-" in directory.name:
                        continue
                    expected_names = ({"ckpt-i{:06d}".format(i) for i in GRID} | {"ckpt-final"}
                                      if kind == "development" else {"final", "selected"})
                    if directory.name not in expected_names:
                        continue
                    if (directory / "spec.json").is_file() or (directory / "metrics.json").is_file():
                        continue
                    contents = list(directory.iterdir())
                    if any(not p.is_file() or not p.name.startswith("spec.json.writing") for p in contents):
                        raise RecoveryError("Evaluation has data without its specification; preserved: " + str(directory))
                    operations.append(directory)
    if not check_only:
        for directory in operations:
            destination = root / "workflow/finish-recovery" / ("empty-evaluation-" + str(time.time_ns()))
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.rename(str(directory), str(destination))
            print("Preserved incomplete evaluation initialization at " + str(destination), flush=True)
    return {"initialization_directories": [str(p) for p in operations], "check_only": check_only}


def saved_training_progress(project):
    """Read actual durable checkpoints, independent of lagging JSON sidecars.

    This is an interruption/progress measure, not a scientific completion gate.
    The full recovery validator must still pass before resumed optimization.
    """
    import torch
    root = Path(project).resolve()
    rows = []
    total = 0
    for seed in SEEDS:
        for variant in VARIANTS:
            directory = root / FULL / variant / ("seed" + str(seed))
            state_path = directory / "trainer_state.pt"
            iteration = 0
            if state_path.is_file():
                state = torch.load(state_path, map_location="cpu", weights_only=True)
                if not isinstance(state, dict) or not _finite_tensors(state, torch):
                    raise RecoveryError("Unreadable or nonfinite saved state: " + str(state_path))
                iteration = state.get("iteration")
                if type(iteration) is not int or not 0 <= iteration <= 18000:
                    raise RecoveryError("Invalid durable recovery iteration: " + str(state_path))
            total += iteration
            rows.append({"seed": seed, "variant": variant, "saved_update": iteration})
    return {"saved_updates": total, "runs": rows,
            "basis": "Actual atomically saved trainer_state.pt; not resume_position.json; not a completion assertion."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.home() / "DreamNav_Run")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--evaluation", action="store_true")
    parser.add_argument("--progress-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.progress_only:
            print(json.dumps(saved_training_progress(args.project), allow_nan=False), flush=True)
            return 0
        # Every mutating invocation belongs to the latest recorded batch job,
        # not to an interactive Jupyter allocation that also has SLURM_JOB_ID.
        if not args.check_only:
            jobs = json.loads((args.project / "workflow/jobs.json").read_text())
            stage = "evaluate" if args.evaluation else "train"
            latest = next((j for j in reversed(jobs) if j["stage"] == stage), None)
            if not latest or str(latest["job_id"]) != os.environ.get("SLURM_JOB_ID"):
                raise RecoveryError("Recovery edits are internal to the latest managed {} batch job.".format(stage))
        if args.evaluation:
            # Validate completed training before spending CPU time on flights.
            repair_training(args.project, check_only=True)
            repair_empty_evaluations(args.project, args.check_only)
        else:
            repair_training(args.project, args.check_only)
    except Exception as error:
        print("RECOVERY STOPPED: " + str(error), file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
