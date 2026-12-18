"""Paired aggregation and orchestration checks; no actual simulator flights."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from dreamnav import quantized_navigation as nav
from dreamnav.config import EnvConfig, config_dict


def row(arm, course, latency, *, success=False, collision=False, timeout=True, decisions=10):
    return {"arm": arm, "layout_id": course, "latency_mean_ms": latency,
            "success": success, "collision": collision, "timeout": timeout,
            "waypoints_reached": 3 if success else 1, "deadline_miss_fraction": 0.0,
            "decisions": decisions, "duration_s": decisions / 10,
            "controller": "mpc+subgoal", "latency_p95_ms": latency,
            "path_length_m": 1.0, "return": 0.0, "episode_wall_seconds": 0.1}


def metadata():
    fp = {"env_config": config_dict(EnvConfig()), "train_transitions": 100,
          "collision_a": 1.2, "collision_b": -0.3, "risk_threshold": 0.7,
          "calibration": {"regime": "planner"}, "lead_steps": None}
    qi = deepcopy(fp)
    qi["architecture"] = "gru"
    qi["quantization"] = {"format": "dreamnav-gru-dynamic-int8-v1", "source_sha256": "source",
                          "engine": "x86"}
    return fp, qi


def test_equal_course_weighting_and_paired_success_changes():
    rows = [row("fp32", 1431000, 10, success=True, timeout=False, decisions=100),
            row("int8", 1431000, 5, collision=True, timeout=False, decisions=1),
            row("int8", 1431001, 20, success=True, timeout=False, decisions=100),
            row("fp32", 1431001, 40, timeout=True, decisions=1)]
    result = nav.aggregate_pairs(rows, [1431000, 1431001])
    assert result["arms"]["fp32"]["mean_decision_latency_ms"] == 25
    assert result["arms"]["int8"]["mean_decision_latency_ms"] == 12.5
    assert result["paired"]["ratio_of_course_mean_latencies_fp32_over_int8"] == 2
    assert result["paired"]["mean_latency_change_ms_int8_minus_fp32"] == -12.5
    assert result["paired"]["success_gained"] == result["paired"]["success_lost"] == 1
    assert result["paired"]["collision_added"] == 1
    assert result["arms"]["fp32"]["timeouts"] == 1
    assert result["arms"]["int8"]["collisions"] == 1
    assert "confidence" not in result["paired"]


@pytest.mark.parametrize("bad", ["missing", "duplicate", "unknown", "unplanned"])
def test_aggregation_rejects_unmatched_flights(bad):
    rows = [row("fp32", 1431000, 10), row("int8", 1431000, 5)]
    if bad == "missing":
        rows.pop()
    elif bad == "duplicate":
        rows.append(rows[0])
    elif bad == "unknown":
        rows[1]["arm"] = "other"
    else:
        rows[1]["layout_id"] = 1431001
    with pytest.raises(ValueError):
        nav.aggregate_pairs(rows, [1431000])


@pytest.mark.parametrize("latency", [float("nan"), float("inf"), 0, -1])
def test_aggregation_rejects_invalid_latencies(latency):
    with pytest.raises(ValueError, match="latency"):
        nav.aggregate_pairs([row("fp32", 1431000, latency), row("int8", 1431000, 1)], [1431000])


@pytest.mark.parametrize("start,n,steps", [(999999, 1, 600), (1999999, 2, 600),
                                         (1431000, 0, 600), (1431000, 1, 0),
                                         (1431000, True, 600)])
def test_course_range_must_be_valid(start, n, steps):
    with pytest.raises(ValueError, match="validation block"):
        nav.course_spec(start, n, steps)


@pytest.mark.parametrize("start,n", [(1440000, 1), (1440149, 1), (1439999, 2), (1430000, 5)])
def test_bptt_courses_are_preserved(start, n):
    with pytest.raises(ValueError, match="BPTT"):
        nav.course_spec(start, n, 600)


def test_existing_evaluation_ledger_is_respected():
    with pytest.raises(ValueError, match="existing evaluation"):
        nav.course_spec(1420000, 1, 600)
    assert nav.course_spec(1431000, 5, 600)["layout_ids"] == list(range(1431000, 1431005))


def test_metadata_requires_source_hash_and_unchanged_calibration():
    fp, qi = metadata()
    assert nav.validate_metadata(fp, qi, "source")["collision_a"] == 1.2
    with pytest.raises(ValueError, match="SHA256"):
        nav.validate_metadata(fp, qi, "different source")
    qi["collision_b"] += 0.1
    with pytest.raises(ValueError, match="calibration"):
        nav.validate_metadata(fp, qi, "source")


def test_metadata_rejects_changed_environment_and_wrong_model_kind():
    fp, qi = metadata()
    qi["env_config"]["navigation_hz"] = 20
    with pytest.raises(ValueError, match="env_config"):
        nav.validate_metadata(fp, qi, "source")
    fp, qi = metadata()
    qi.pop("quantization")
    with pytest.raises(ValueError, match="INT8"):
        nav.validate_metadata(fp, qi, "source")


def test_fresh_controller_and_environment_use_the_same_course_seed(monkeypatch):
    events = []

    class Env:
        def __init__(self, config):
            events.append(("env", id(self)))
            self.steps = 2
        def close(self):
            events.append(("env_close", id(self)))

    class Controller:
        def __init__(self, name, config, checkpoint, mpc_config, seed):
            self.seed = seed
            events.append(("controller", str(checkpoint), seed))
        def close(self):
            events.append(("controller_close", self.seed))

    def run_episode(env, controller, seed):
        assert controller.seed == seed
        return row("fp32", seed, 1), np.zeros((3, 3))

    monkeypatch.setitem(sys.modules, "dreamnav.env", SimpleNamespace(DreamNavEnv=Env))
    monkeypatch.setitem(sys.modules, "dreamnav.evaluate", SimpleNamespace(run_episode=run_episode))
    monkeypatch.setitem(sys.modules, "dreamnav.route_subgoals", SimpleNamespace(RouteSubgoalController=Controller))
    for checkpoint in ("fp.pt", "int8.pt", "fp.pt"):
        nav._run_flight(checkpoint, EnvConfig(scenario="challenge"), nav.MPCConfig(), 1431000)
    assert sum(event[0] == "env" for event in events) == 3
    assert sum(event[0] == "env_close" for event in events) == 3
    assert [event[2] for event in events if event[0] == "controller"] == [1431000] * 3


def fake_compare_inputs(tmp_path, monkeypatch):
    fp, qi = tmp_path / "fp32.pt", tmp_path / "int8.pt"
    fp.write_bytes(b"original fp32 checkpoint")
    qi.write_bytes(b"quantized checkpoint")
    monkeypatch.setattr(nav, "_load_pair", lambda *args: {"collision_a": 1., "collision_b": 0.})
    return fp, qi, tmp_path / "navigation"


def test_orchestration_writes_spec_before_flights_alternates_order_and_keeps_sources(tmp_path, monkeypatch):
    fp, qi, out = fake_compare_inputs(tmp_path, monkeypatch)
    before = fp.read_bytes(), qi.read_bytes()
    calls = []
    def flight(checkpoint, config, mpc, course):
        assert (out / "spec.json").is_file()
        assert mpc.horizon == 10 and mpc.candidates == 128 and mpc.iterations == 4
        assert config.scenario == "challenge" and config.max_steps == 600
        arm = "fp32" if checkpoint == fp else "int8"
        calls.append((course, arm))
        return row(arm, course, 10 if arm == "fp32" else 5), np.zeros((11, 3))
    monkeypatch.setattr(nav, "_run_flight", flight)
    result = nav.compare_navigation(fp, qi, out, episodes=2)
    assert calls == [(1431000, "fp32"), (1431000, "int8"), (1431001, "int8"), (1431001, "fp32")]
    assert (fp.read_bytes(), qi.read_bytes()) == before
    assert result["complete"] is True
    assert len(list(csv.DictReader((out / "episodes.csv").open()))) == 4
    with np.load(out / "trajectories.npz", allow_pickle=False) as paths:
        assert len(paths.files) == 4
    assert json.loads((out / "spec.json").read_text())["runtime"]["torch_threads"] == 1
    assert "pilot" in (out / "NAVIGATION_REPORT.md").read_text()
    with pytest.raises(ValueError, match="already exists"):
        nav.compare_navigation(fp, qi, out, episodes=2)


def test_interrupted_flight_preserves_completed_csv_without_a_complete_result(tmp_path, monkeypatch):
    fp, qi, out = fake_compare_inputs(tmp_path, monkeypatch)
    calls = []
    def flight(checkpoint, config, mpc, course):
        calls.append(checkpoint)
        if len(calls) == 2:
            raise RuntimeError("simulated flight failure")
        return row("fp32", course, 10), np.zeros((11, 3))
    monkeypatch.setattr(nav, "_run_flight", flight)
    with pytest.raises(RuntimeError, match="simulated"):
        nav.compare_navigation(fp, qi, out, episodes=2)
    assert len(list(csv.DictReader((out / "episodes.csv").open()))) == 1
    assert not (out / "navigation_results.json").exists()
    assert json.loads((out / "INCOMPLETE.json").read_text())["completed_flights"] == 1
    with np.load(out / "trajectories.npz", allow_pickle=False) as paths:
        assert paths.files == ["fp32_course_1431000"]


def test_short_check_report_does_not_claim_full_navigation_quality():
    result = nav.aggregate_pairs([row("fp32", 1431000, 2), row("int8", 1431000, 1)], [1431000])
    report = nav.render_report(result, {"courses": {"max_steps": 3}})
    assert "shortened compatibility check" in report
    assert "timeouts do not measure the full mission" in report
    assert "not establish unchanged navigation quality" in report
