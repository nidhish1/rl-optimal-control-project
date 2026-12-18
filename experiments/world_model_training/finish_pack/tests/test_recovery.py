"""Interruption and preservation tests against real PyTorch policy artifacts.

The large original recording corpus is irrelevant to these recovery boundaries.
Only audit_project is replaced in small fixtures; checkpoint parsing, optimizer
state, saved CSV validation, and filesystem operations remain real.
"""
from copy import deepcopy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

PACK = Path(__file__).resolve().parents[1]
WORKSPACE = PACK.parent
BASELINE = WORKSPACE / "baseline" / "DreamNav_Run"
if os.environ.get("DREAMNAV_PROJECT"):
    BASELINE = Path(os.environ["DREAMNAV_PROJECT"]).expanduser()
elif not BASELINE.is_dir():
    BASELINE = Path.home() / "DreamNav_Run"
if str(PACK) not in sys.path:
    sys.path.insert(0, str(PACK))
if str(BASELINE) not in sys.path:
    sys.path.insert(0, str(BASELINE))

from dreamnav_finish import recovery
from dreamnav.bptt_study import LOG_COLUMNS
from dreamnav.config import EnvConfig, config_dict
from dreamnav.policy import CriticMLP, PolicyMLP


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def csv_bytes(iterations, *, columns=LOG_COLUMNS):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(columns)
    for iteration in iterations:
        writer.writerow((iteration, iteration * 1024 * 16,
                         iteration + 1.0, iteration, iteration / 2,
                         iteration / 2, -0.2, 0.1, 0.5, 0.0, 0.8, 800,
                         0.02, 0))
    return stream.getvalue().encode()


def tree_hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture(autouse=True)
def single_torch_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "project with spaces"
    root.mkdir()
    monkeypatch.setattr(recovery, "audit_project", lambda root: {"test_fixture": True})
    return root


def make_run(project, *, variant="conditional", seed=0, iteration=250, complete=False):
    directory = project / recovery.FULL / variant / f"seed{seed}"
    directory.mkdir(parents=True)
    torch.manual_seed(92 + seed)
    policy, critic = PolicyMLP(), CriticMLP()
    actor_optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, betas=(0.9, 0.95))
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4, betas=(0.9, 0.95))
    if iteration:
        for model, optimizer, steps in ((policy, actor_optimizer, iteration),
                                        (critic, critic_optimizer, iteration * 20)):
            for parameter in model.parameters():
                parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            optimizer.zero_grad()
            for state in optimizer.state.values():
                state["step"].fill_(steps)
    record = {
        "variant": variant, "seed": seed, "complete": complete,
        "iterations": 18000, "checkpoint_iterations": list(recovery.GRID),
        "n": 1024, "horizon": 16, "gamma": 0.99, "lam": 0.95,
        "actor_lr": 3e-4, "critic_lr": 3e-4, "device": "cpu", "threads": 8,
        "source_sha256": "a" * 64, "world_sha256": "b" * 64,
        "data_sha256": "c" * 64, "initial_parameters_sha256": "d" * 64,
        "env_config": config_dict(EnvConfig(scenario="challenge")),
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "numpy": np.__version__, "platform": platform.platform(),
                    "device": platform.processor()},
    }
    payload = {"policy": policy.state_dict(), "mean": torch.zeros(44),
               "std": torch.ones(44), "clip": 10.0}
    for update in recovery.GRID:
        if update > iteration:
            continue
        checkpoint = directory / f"ckpt-i{update:06d}"
        checkpoint.mkdir()
        torch.save(payload, checkpoint / "policy.pt")
        training = {key: record[key] for key in
                    ("variant", "seed", "source_sha256", "world_sha256", "data_sha256",
                     "initial_parameters_sha256", "env_config")}
        training.update(
            imagined_transitions=update * 1024 * 16,
            train_transitions=update * 1024 * 16,
            sim_transitions=0,
            bptt={"n": 1024, "horizon": 16, "gamma": 0.99, "lam": 0.95,
                  "learning_rate": 3e-4, "device": "cpu", "threads": 8,
                  "iterations": update, "variant": variant})
        dump_json(checkpoint / "training.json", training)
    if complete:
        assert iteration == 18000
        final = directory / "ckpt-final"
        shutil.copytree(directory / "ckpt-i018000", final)
        record["final_policy_sha256"] = recovery.file_hash(final / "policy.pt")
    dump_json(directory / "run.json", record)
    (directory / "rollouts.csv").write_bytes(csv_bytes(range(1, iteration + 1)))
    state = {
        "iteration": iteration, "policy": policy.state_dict(), "critic": critic.state_dict(),
        "policy_optimizer": actor_optimizer.state_dict(),
        "critic_optimizer": critic_optimizer.state_dict(),
        "generator_rng": torch.Generator().manual_seed(seed).get_state(),
        "torch_rng": torch.get_rng_state(), "cuda_rng": [],
        "training_seconds": float(iteration), "setup_seconds": 1.0,
        "resumed_setup_seconds": 0.0, "rollout_seconds": iteration / 2,
        "update_seconds": iteration / 2, "checkpoint_seconds": 0.1,
        "actor_loss": -0.2, "critic_loss": 0.1,
    }
    torch.save(state, directory / "trainer_state.pt")
    dump_json(directory / "resume_position.json", {"iteration": iteration})
    return directory, record, state


def test_partial_numeric_suffix_is_discarded_by_position():
    saved = csv_bytes(range(1, 251))
    # The original int(row["iteration"]) filter mistook this for update 2.
    assert recovery.validate_csv_prefix(saved + b"2", LOG_COLUMNS, 250) == saved


def test_unsaved_complete_rows_and_arbitrary_partial_tail_are_discarded():
    saved = csv_bytes(range(1, 251))
    raw = csv_bytes(range(1, 301)) + b'"broken,\xff'
    assert recovery.validate_csv_prefix(raw, LOG_COLUMNS, 250) == saved


def test_zero_update_state_keeps_only_the_header():
    header = csv_bytes([])
    assert recovery.validate_csv_prefix(header + b"1", LOG_COLUMNS, 0) == header


@pytest.mark.parametrize("raw,iteration", [
    (csv_bytes([1]), 2),
    (csv_bytes([1, 3]), 2),
    (csv_bytes([1, 1]), 2),
    (csv_bytes([1, 2]).replace(b"32768", b"32767"), 2),
    (csv_bytes([1, 2]).replace(b"0.02", b"nan", 1), 2),
    (csv_bytes([1, 2]).rstrip(b"\r\n"), 2),
    (csv_bytes([1, 2], columns=tuple(reversed(LOG_COLUMNS))), 2),
])
def test_missing_or_invalid_saved_rows_are_rejected(raw, iteration):
    with pytest.raises(recovery.RecoveryError):
        recovery.validate_csv_prefix(raw, LOG_COLUMNS, iteration)


def test_repair_uses_actual_state_preserves_backup_and_is_idempotent(project):
    directory, record, state = make_run(project)
    valid = (directory / "rollouts.csv").read_bytes()
    original = valid + b"2"
    (directory / "rollouts.csv").write_bytes(original)
    # resume_position is deliberately stale: it is written after the true state.
    dump_json(directory / "resume_position.json", {"iteration": 0})
    before_state = recovery.file_hash(directory / "trainer_state.pt")
    before_run = (directory / "run.json").read_bytes()
    result = recovery.repair_training(project)
    assert result["repaired_csvs"] == 1
    assert (directory / "rollouts.csv").read_bytes() == valid
    assert recovery.file_hash(directory / "trainer_state.pt") == before_state
    assert (directory / "run.json").read_bytes() == before_run
    backup_csv = list((project / "workflow/finish-recovery").rglob("rollouts.csv"))
    assert len(backup_csv) == 1 and backup_csv[0].read_bytes() == original
    journals = list((project / "workflow/finish-recovery").rglob("recovery.json"))
    assert len(journals) == 1
    journal = json.loads(journals[0].read_text())
    assert journal["runs"][0]["saved_update"] == 250
    assert journal["runs"][0]["removed_bytes"] == 1
    assert recovery.repair_training(project)["repaired_csvs"] == 0


def test_check_only_does_not_change_any_bytes(project):
    directory, _, _ = make_run(project)
    with (directory / "rollouts.csv").open("ab") as stream:
        stream.write(b"2")
    before = tree_hashes(project)
    result = recovery.repair_training(project, check_only=True)
    assert result["repaired_csvs"] == 0
    assert result["runs"][0]["csv_tail_needs_trim"]
    assert tree_hashes(project) == before


def test_all_runs_validate_before_any_csv_repair(project):
    first, _, _ = make_run(project, variant="conditional")
    with (first / "rollouts.csv").open("ab") as stream:
        stream.write(b"2")
    second, _, _ = make_run(project, variant="weighted")
    (second / "rollouts.csv").write_bytes(csv_bytes(range(1, 250)))
    before = tree_hashes(project)
    with pytest.raises(recovery.RecoveryError, match="missing rows"):
        recovery.repair_training(project)
    assert tree_hashes(project) == before


def test_missing_past_scientific_checkpoint_cannot_be_invented(project):
    directory, _, _ = make_run(project, iteration=500)
    shutil.rmtree(directory / "ckpt-i000250")
    before = tree_hashes(project)
    with pytest.raises(recovery.RecoveryError, match="cannot be silently reconstructed"):
        recovery.repair_training(project)
    assert tree_hashes(project) == before


def test_future_partial_scientific_checkpoint_does_not_prevent_resume(project):
    directory, _, _ = make_run(project, iteration=250)
    future = directory / "ckpt-i000500"
    future.mkdir()
    (future / "policy.pt").write_bytes(b"incomplete future policy")
    before = tree_hashes(project)
    recovery.repair_training(project)
    assert tree_hashes(project) == before


@pytest.mark.parametrize("damage", ["missing_grid", "corrupt_grid", "corrupt_final", "missing_final_metadata"])
def test_completed_marker_cannot_hide_checkpoint_damage(project, damage):
    directory, record, _ = make_run(project, iteration=18000, complete=True)
    if damage == "missing_grid":
        shutil.rmtree(directory / "ckpt-i000500")
    elif damage == "corrupt_grid":
        (directory / "ckpt-i000500/policy.pt").write_bytes(b"invalid tensor archive")
    elif damage == "corrupt_final":
        (directory / "ckpt-final/policy.pt").write_bytes(b"invalid final archive")
    else:
        (directory / "ckpt-final/training.json").unlink()
    before = tree_hashes(project)
    with pytest.raises(Exception):
        recovery.repair_training(project)
    assert tree_hashes(project) == before


@pytest.mark.parametrize("field", ["env_config", "bptt", "train_transitions"])
def test_checkpoint_environment_and_budget_must_match_run(project, field):
    directory, record, _ = make_run(project)
    path = directory / "ckpt-i000250/training.json"
    changed = json.loads(path.read_text())
    if field == "env_config":
        changed[field]["collision_weight"] = 99
    elif field == "bptt":
        changed[field]["horizon"] = 8
    else:
        changed[field] += 1
    dump_json(path, changed)
    with pytest.raises(recovery.RecoveryError):
        recovery.validate_grid(directory, record, 250, torch, PolicyMLP)


def test_equivalent_reserialization_still_fails_original_byte_alias_contract(project):
    directory, record, _ = make_run(project, iteration=18000, complete=True)
    final = directory / "ckpt-final/policy.pt"
    payload = torch.load(final, map_location="cpu", weights_only=True)
    # A different internal archive prefix changes bytes, despite identical tensors.
    rewritten = directory / "other-prefix.pt"
    torch.save(payload, rewritten)
    shutil.copyfile(rewritten, final)
    record["final_policy_sha256"] = recovery.file_hash(final)
    assert record["final_policy_sha256"] != recovery.file_hash(directory / "ckpt-i018000/policy.pt")
    with pytest.raises(recovery.RecoveryError, match="exact alias"):
        recovery.validate_grid(directory, record, 18000, torch, PolicyMLP)


@pytest.mark.parametrize("damage", ["missing_adam", "wrong_adam_shape", "wrong_cpu_rng", "missing_cuda_rng"])
def test_corrupt_optimizer_or_rng_cannot_pass_resume_validation(project, damage):
    _, record, state = make_run(project)
    changed = deepcopy(state)
    if damage == "missing_adam":
        changed["policy_optimizer"]["state"] = {}
    elif damage == "wrong_adam_shape":
        item = next(iter(changed["policy_optimizer"]["state"].values()))
        item["exp_avg"] = torch.zeros(1)
    elif damage == "wrong_cpu_rng":
        changed["torch_rng"] = torch.zeros(3, dtype=torch.uint8)
    else:
        record["device"] = "cuda"
        changed["cuda_rng"] = []
    with pytest.raises(Exception):
        recovery.validate_recovery_state(changed, record, torch, PolicyMLP, CriticMLP)


def test_frozen_training_is_never_trimmed(project):
    directory, _, _ = make_run(project)
    with (directory / "rollouts.csv").open("ab") as stream:
        stream.write(b"2")
    dump_json(project / recovery.FULL / "frozen_study.json", {"frozen": "fixture"})
    before = tree_hashes(project)
    with pytest.raises(recovery.RecoveryError, match="frozen study"):
        recovery.repair_training(project)
    assert tree_hashes(project) == before


def test_valid_completed_frozen_run_is_verified_without_writes(project):
    make_run(project, iteration=18000, complete=True)
    dump_json(project / recovery.FULL / "frozen_study.json", {"frozen": "fixture"})
    before = tree_hashes(project)
    result = recovery.repair_training(project)
    assert result["runs"][0]["complete"] and result["runs"][0]["checkpoints_verified"]
    assert tree_hashes(project) == before


def evaluation_dir(project, *, kind="development", label="ckpt-i000250"):
    directory = project / recovery.FULL / "evaluation" / kind / "conditional/seed0" / label
    directory.mkdir(parents=True)
    return directory


def test_empty_evaluation_initialization_is_archived_with_partial_spec(project):
    directory = evaluation_dir(project)
    partial = b'{"schema_version": '
    (directory / "spec.json.writing").write_bytes(partial)
    result = recovery.repair_empty_evaluations(project)
    assert result["initialization_directories"] == [str(directory)]
    assert not directory.exists()
    originals = list((project / "workflow/finish-recovery").rglob("spec.json.writing"))
    assert len(originals) == 1 and originals[0].read_bytes() == partial


def test_empty_evaluation_preview_does_not_move_directory(project):
    directory = evaluation_dir(project)
    result = recovery.repair_empty_evaluations(project, check_only=True)
    assert result["initialization_directories"] == [str(directory)]
    assert directory.is_dir() and not (project / "workflow/finish-recovery").exists()


def test_evaluation_data_without_provenance_is_preserved_and_refused(project):
    directory = evaluation_dir(project)
    (directory / "episodes.csv").write_text("layout_id,success\n1430000,True\n")
    before = tree_hashes(project)
    with pytest.raises(recovery.RecoveryError, match="data without its specification"):
        recovery.repair_empty_evaluations(project)
    assert directory.is_dir() and tree_hashes(project) == before


def test_unrecognized_empty_evaluation_folder_is_not_moved(project):
    directory = evaluation_dir(project, label="user-notes")
    assert recovery.repair_empty_evaluations(project)["initialization_directories"] == []
    assert directory.is_dir()


def test_frozen_development_is_preserved_but_empty_confirmation_can_restart(project):
    development = evaluation_dir(project)
    confirmation = evaluation_dir(project, kind="confirmation", label="selected")
    dump_json(project / recovery.FULL / "frozen_study.json", {"frozen": "fixture"})
    frozen_bytes = (project / recovery.FULL / "frozen_study.json").read_bytes()
    result = recovery.repair_empty_evaluations(project)
    assert result["initialization_directories"] == [str(confirmation)]
    assert development.is_dir() and not confirmation.exists()
    assert (project / recovery.FULL / "frozen_study.json").read_bytes() == frozen_bytes


def test_direct_mutation_requires_latest_batch_job_identity(project, monkeypatch):
    dump_json(project / "workflow/jobs.json", [{"stage": "train", "job_id": "901"}])
    monkeypatch.setenv("SLURM_JOB_ID", "900")
    called = []
    monkeypatch.setattr(recovery, "repair_training", lambda *a, **k: called.append(True))
    assert recovery.main(["--project", str(project)]) == 2
    assert called == []


def progress_cli(project):
    """Exercise the shipped shell/launch entry points, not an injected reader."""
    environment = dict(os.environ)
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
    # An unrelated activated environment must not poison the persistent entry
    # point. finish.sh explicitly clears both variables before selecting Python.
    environment["PYTHONHOME"] = "/nonexistent/dreamnav-test-pythonhome"
    environment["PYTHONPATH"] = "/nonexistent/dreamnav-test-pythonpath"
    return subprocess.run(["bash", str(PACK / "finish.sh"), "repair-training", "--project", str(project),
                           "--progress-only"], capture_output=True, text=True, check=False,
                          timeout=45, env=environment)


@pytest.mark.parametrize("sidecar", ["{unfinished", '{"iteration": 0}', '{"iteration": 18000}'])
def test_real_progress_cli_uses_durable_tensor_ignores_sidecars_and_metadata(project, sidecar):
    first, _, _ = make_run(project, iteration=250)
    second, _, _ = make_run(project, variant="weighted", seed=1, iteration=500)
    for directory in (first, second):
        (directory / "resume_position.json").write_text(sidecar)
        (directory / "run.json").write_text("{interrupted metadata")
    before = tree_hashes(project)
    response = progress_cli(project)
    assert response.returncode == 0, response.stderr
    result = json.loads(response.stdout)
    assert result["saved_updates"] == 750
    rows = {(row["variant"], row["seed"]): row["saved_update"] for row in result["runs"]}
    assert rows[("conditional", 0)] == 250
    assert rows[("weighted", 1)] == 500
    assert len(rows) == 12
    assert sum(rows.values()) == 750
    assert tree_hashes(project) == before


@pytest.mark.parametrize("damage", ["negative", "over_budget", "nonfinite_tensor", "nonfinite_scalar", "not_integer"])
def test_real_progress_cli_rejects_invalid_saved_state_without_changes(project, damage):
    directory, _, _ = make_run(project, iteration=250)
    path = directory / "trainer_state.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if damage == "negative":
        state["iteration"] = -1
    elif damage == "over_budget":
        state["iteration"] = 18001
    elif damage == "not_integer":
        state["iteration"] = 250.0
    elif damage == "nonfinite_tensor":
        next(iter(state["policy"].values())).view(-1)[0] = float("nan")
    else:
        state["actor_loss"] = float("inf")
    torch.save(state, path)
    before = tree_hashes(project)
    response = progress_cli(project)
    assert response.returncode == 2
    assert "RECOVERY STOPPED:" in response.stderr
    assert response.stdout == ""
    assert tree_hashes(project) == before

