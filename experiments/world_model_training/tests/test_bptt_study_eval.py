"""Study checks focus on selection leakage, course pairing, and provenance drift."""
import csv
from dataclasses import asdict
import json

import pytest

from dreamnav import bptt_study_eval as study
from dreamnav.config import EnvConfig


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def make_run(root, variant, seed=0, complete=True):
    directory = root / variant / f"seed{seed}"
    run = {"complete": complete, "variant": variant, "seed": seed,
           "world_sha256": "world", "data_sha256": "data", "source_sha256": "source",
           "n": 4, "horizon": 3, "iterations": 10, "checkpoint_iterations": [0, 10],
           "actor_lr": 3e-4, "critic_lr": 3e-4, "gamma": 0.99, "lam": 0.95,
           "scenario": "challenge", "subgoal": True, "env_config": asdict(EnvConfig(scenario="challenge")),
           "device": "cpu", "threads": 1, "critic_epochs": 5, "critic_minibatches": 4,
           "initial_parameters_sha256": f"initial-{seed}",
           "runtime": {"python": "3.12", "torch": "test", "numpy": "test", "device": "cpu"}}
    write(directory / "run.json", run)
    for label, iteration in (("ckpt-i000000", 0), ("ckpt-i000010", 10), ("ckpt-final", 10)):
        checkpoint = directory / label
        write(checkpoint / "training.json", {"env_config": asdict(EnvConfig(scenario="challenge")),
                                             "bptt": {"iterations": iteration}, "wall_seconds": iteration + 2,
                                             "setup_seconds": 2, "train_transitions": iteration * 12})
        (checkpoint / "policy.pt").write_bytes(f"policy-{variant}-{seed}-{iteration}".encode())
    return directory


@pytest.fixture
def fake_flights(monkeypatch):
    calls = []

    def flight(checkpoint, directory, spec):
        calls.append((str(checkpoint), list(spec["courses"]["layout_ids"])))
        iteration = json.loads((checkpoint / "training.json").read_text())["bptt"]["iterations"]
        variant = checkpoint.parent.parent.name
        # All variants select the earlier checkpoint on goal progress. Final-course
        # scoring deliberately reverses that pattern, so it cannot silently reselect.
        final = spec["courses"]["course_start"] == 1_440_000
        gp = (0.2 if iteration else 0.8) if not final else (0.9 if iteration else 0.1)
        success = variant != "legacy" and final
        rows = [{"controller": "policy+subgoal", "layout_id": lid, "success": success,
                 "collision": not success, "timeout": False, "return": gp * 10,
                 "path_length_m": 1.0, "duration_s": 1.0, "latency_mean_ms": 0.01,
                 "latency_p95_ms": 0.02, "deadline_miss_fraction": 0.0, "waypoints_reached": 0}
                for lid in spec["courses"]["layout_ids"]]
        with (directory / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write(directory / "summary.json", {"env_config": spec["env_config"]})
        (directory / "trajectories.npz").write_bytes(b"fixture-trajectories")
        write(directory / "goal_progress.json", {"policy+subgoal": {
            "layout_ids": spec["courses"]["layout_ids"], "gp": [gp] * len(rows),
            "mean_gp": gp, "episodes": len(rows)}})

    monkeypatch.setattr(study, "_run_flight", flight)
    monkeypatch.setattr(study, "_plot_curves", lambda root, rows: "fixture_plot.png")
    return calls


def matrix(root):
    for variant in study.VARIANTS:
        make_run(root, variant)


def test_selection_uses_development_gp_and_earliest_update_not_success():
    points = [{"checkpoint": "a", "iterations": 10, "mean_gp": 0.8, "success_rate": 0.0},
              {"checkpoint": "b", "iterations": 20, "mean_gp": 0.8, "success_rate": 1.0},
              {"checkpoint": "c", "iterations": 0, "mean_gp": 0.7, "success_rate": 1.0}]
    assert study.select_checkpoint(points)["checkpoint"] == "a"


def test_paired_courses_use_keys_and_reject_missing_courses():
    result = study.paired_course_stats({8: 1.0, 3: 0.0}, {3: 0.0, 8: 0.0}, bootstrap_samples=1000)
    assert result["difference"] == 0.5
    assert result["wins"] == 1 and result["ties"] == 1
    assert result["ci95"] == [0.0, 1.0]
    with pytest.raises(ValueError, match="identical"):
        study.paired_course_stats({3: 1.0}, {8: 1.0})


def test_prefix_averaging_treats_course_as_sampling_unit():
    metrics = [{"courses": [{"layout_id": 1, "success": True}, {"layout_id": 2, "success": False}]},
               {"courses": [{"layout_id": 2, "success": True}, {"layout_id": 1, "success": False}]}]
    assert study._course_means(metrics, "success") == {1: 0.5, 2: 0.5}


def test_development_resume_requires_same_spec_and_unchanged_outputs(tmp_path, fake_flights):
    make_run(tmp_path, "legacy")
    study.evaluate_study(tmp_path, episodes=2)
    assert len(fake_flights) == 3
    study.evaluate_study(tmp_path, episodes=2)
    assert len(fake_flights) == 3
    with pytest.raises(ValueError, match="already locked"):
        study.evaluate_study(tmp_path, episodes=3)
    csv_file = tmp_path / "evaluation/development/legacy/seed0/ckpt-i000000/episodes.csv"
    csv_file.write_text(csv_file.read_text().replace("False,True", "True,False"))
    with pytest.raises(ValueError, match="changed after completion"):
        study.evaluate_study(tmp_path, episodes=2)


def test_incomplete_and_missing_declared_checkpoints_are_refused(tmp_path, fake_flights):
    run = make_run(tmp_path, "legacy", complete=False)
    with pytest.raises(ValueError, match="Incomplete"):
        study.evaluate_study(tmp_path, episodes=2)
    metadata = json.loads((run / "run.json").read_text())
    metadata["complete"] = True
    metadata["checkpoint_iterations"] = [0, 5, 10]
    write(run / "run.json", metadata)
    with pytest.raises(ValueError, match="declared checkpoints"):
        study.evaluate_study(tmp_path, episodes=2)


def test_freeze_requires_full_seed_matrix_and_matched_training(tmp_path, fake_flights):
    matrix(tmp_path)
    study.evaluate_study(tmp_path, episodes=2)
    with pytest.raises(ValueError, match="four-arm seed matrix"):
        study.freeze_study(tmp_path, episodes=2)
    path = tmp_path / "weighted/seed0/run.json"
    run = json.loads(path.read_text())
    run["actor_lr"] = 1e-3
    write(path, run)
    with pytest.raises(ValueError, match="not comparable"):
        study.freeze_study(tmp_path, episodes=2, expected_seeds=(0,))


@pytest.mark.parametrize("change", ["environment", "runtime", "initial_parameters"])
def test_freeze_rejects_unmatched_conditions_before_any_final_flight(tmp_path, fake_flights, change):
    matrix(tmp_path)
    study.evaluate_study(tmp_path, episodes=2)
    path = tmp_path / "weighted/seed0/run.json"
    run = json.loads(path.read_text())
    if change == "environment":
        run["env_config"]["collision_weight"] = 99
    elif change == "runtime":
        run["runtime"]["torch"] = "another-version"
    else:
        run["initial_parameters_sha256"] = "different-initial-actor-and-critic"
    write(path, run)
    message = "initial parameters differ" if change == "initial_parameters" else "not comparable"
    with pytest.raises(ValueError, match=message):
        study.freeze_study(tmp_path, episodes=2, expected_seeds=(0,))
    assert len(fake_flights) == 12


def test_confirm_preserves_dev_selection_and_resumes_exact_flights(tmp_path, fake_flights):
    matrix(tmp_path)
    study.evaluate_study(tmp_path, episodes=2)
    frozen = study.freeze_study(tmp_path, episodes=2, expected_seeds=(0,))
    assert all(row["selected"]["iterations"] == 0 for row in frozen["selections"].values())
    assert len(fake_flights) == 12
    study.confirm_study(tmp_path)
    assert len(fake_flights) == 20
    study.confirm_study(tmp_path)
    assert len(fake_flights) == 20
    result = study.summarize_study(tmp_path)
    assert result["final_confirmation_complete"] is True
    assert result["paired_success"]["final"]["conditional-minus-legacy"]["difference"] == 1.0
    assert all(row["checkpoint"].endswith("ckpt-i000000")
               for row in result["confirmation"] if row["kind"] == "selected")
    with pytest.raises(ValueError, match="cannot change"):
        study.freeze_study(tmp_path, episodes=3, expected_seeds=(0,))
    with pytest.raises(ValueError, match="frozen"):
        study.evaluate_study(tmp_path, episodes=2)


def test_changed_frozen_final_policy_is_refused_before_flight(tmp_path, fake_flights):
    matrix(tmp_path)
    study.evaluate_study(tmp_path, episodes=2)
    study.freeze_study(tmp_path, episodes=2, expected_seeds=(0,))
    policy = tmp_path / "legacy/seed0/ckpt-final/policy.pt"
    policy.write_bytes(b"different final policy")
    count = len(fake_flights)
    with pytest.raises(ValueError, match="Final policy differs"):
        study.confirm_study(tmp_path)
    assert len(fake_flights) == count


def test_final_courses_must_be_disjoint_and_outside_spent_ledger(tmp_path, fake_flights):
    matrix(tmp_path)
    study.evaluate_study(tmp_path, episodes=2)
    with pytest.raises(ValueError, match="overlap"):
        study.freeze_study(tmp_path, course_start=1_430_001, episodes=2, expected_seeds=(0,))
    with pytest.raises(ValueError, match="ledger"):
        study.freeze_study(tmp_path, course_start=1_420_000, episodes=2, expected_seeds=(0,))
