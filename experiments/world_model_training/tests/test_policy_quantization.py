import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, config_dict
from dreamnav.policy import PolicyMLP, load_policy, normalize, save_policy
from dreamnav import policy_quantization as pq


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(21)
    source = tmp_path / "original"
    source.mkdir()
    policy = PolicyMLP().eval()
    mean = torch.linspace(-1, 1, 44)
    std = torch.linspace(.2, 2, 44)
    save_policy(source / "policy.pt", policy, mean, std, clip=7.0)
    (source / "training.json").write_text(json.dumps({"env_config": config_dict(EnvConfig(scenario="challenge")),
                                                      "train_transitions": 1024}))
    return source / "policy.pt"


def test_int8_export_preserves_original_normalization_and_exact_safe_reload(checkpoint, tmp_path):
    original_hash = pq.sha256(checkpoint)
    fp32, mean, std, clip = load_policy(checkpoint)
    before = copy.deepcopy(fp32.state_dict())
    quantized = pq.quantize_policy(fp32)
    for key in before:
        torch.testing.assert_close(before[key], fp32.state_dict()[key], rtol=0, atol=0)
    assert sum(isinstance(m, pq.QLinear) for m in quantized.modules()) == 3
    path = tmp_path / "int8.pt"
    pq.save_quantized_policy(path, quantized, mean, std, clip, checkpoint)
    payload = torch.load(path, weights_only=True)
    assert payload["source_sha256"] == original_hash
    assert payload["policy_quantization_format"] == pq.FORMAT
    loaded, loaded_mean, loaded_std, loaded_clip = load_policy(path)
    assert torch.equal(mean, loaded_mean)
    assert torch.equal(std, loaded_std)
    assert clip == loaded_clip
    for n in [1, 128]:
        raw = torch.randn(n, 44)
        x = normalize(raw, mean, std, clip)
        with torch.inference_mode():
            assert torch.equal(quantized(x), loaded(x))
            assert loaded(x).shape == (n, 4)
            assert (loaded(x).abs() <= 1).all()
    assert pq.sha256(checkpoint) == original_hash
    with pytest.raises(ValueError, match="CPU"):
        load_policy(path, device="cuda")


def test_export_pair_copies_controller_metadata_and_keeps_fp32_bytes(checkpoint, tmp_path):
    paths, measurements = pq.export_pair(checkpoint, tmp_path / "exports")
    assert paths["fp32"].read_bytes() == checkpoint.read_bytes()
    assert (paths["int8"].parent / "training.json").read_bytes() == (checkpoint.parent / "training.json").read_bytes()
    assert measurements["int8_bytes"] < measurements["fp32_bytes"]
    assert measurements["safe_reload_exact"] is True
    with pytest.raises(ValueError, match="already exists"):
        pq.export_pair(checkpoint, tmp_path / "exports")


def test_loader_rejects_bad_normalization_and_layer_structure(checkpoint, tmp_path):
    paths, _ = pq.export_pair(checkpoint, tmp_path / "exports")
    payload = torch.load(paths["int8"], weights_only=True)
    invalid = copy.deepcopy(payload)
    invalid["std"][0] = 0
    with pytest.raises(ValueError, match="normalization"):
        pq.load_quantized_policy("unused", payload=invalid)
    invalid = copy.deepcopy(payload)
    invalid["layers"].pop("net.4")
    with pytest.raises(ValueError, match="layer names"):
        pq.load_quantized_policy("unused", payload=invalid)


def test_quantized_policy_loads_through_existing_flight_controller(checkpoint, tmp_path):
    from dreamnav.route_subgoals import SubgoalPolicyController
    paths, _ = pq.export_pair(checkpoint, tmp_path / "exports")
    controller = SubgoalPolicyController("policy+subgoal", EnvConfig(scenario="challenge"), paths["int8"])
    try:
        assert sum(isinstance(m, pq.QLinear) for m in controller.policy.modules()) == 3
        with torch.inference_mode():
            action = controller.policy(normalize(torch.zeros(1, 44), controller.mean, controller.std, controller.clip))
        assert action.shape == (1, 4)
        assert torch.isfinite(action).all()
    finally:
        controller.close()


def test_course_spec_protects_training_and_old_quantization_courses():
    frozen = {"development_spec": {"layout_ids": [1423456]}, "final_spec": {"layout_ids": [1423457]}}
    assert pq.course_spec(1450000, 50, frozen)["layout_ids"] == list(range(1450000, 1450050))
    for start in [1423456, 1423457, 1430000, 1431000, 1440000]:
        with pytest.raises(ValueError, match="overlap"):
            pq.course_spec(start, 1, frozen)


@pytest.mark.parametrize("start,count", [(999999, 1), (2000000, 1), (1450000, 0), (1450000, -1), (True, 1)])
def test_course_spec_rejects_invalid_ranges(start, count):
    with pytest.raises(ValueError):
        pq.course_spec(start, count, {"development_spec": {"layout_ids": []}, "final_spec": {"layout_ids": []}})


def rows_fixture():
    return [{"seed": seed, "layout_id": course, "precision": arm,
             "success": arm == "int8", "collision": arm == "fp32", "timeout": False,
             "latency_mean_ms": (1.0 if arm == "fp32" else 2.0), "waypoints_reached": (0 if arm == "fp32" else 3)}
            for seed in [0, 1] for course in [1450000, 1450001] for arm in ["fp32", "int8"]]


def test_aggregation_pairs_courses_and_reports_actual_counts():
    result = pq.aggregate(rows_fixture(), [0, 1], [1450000, 1450001])
    assert result["arms"]["int8"]["successes"] == 4
    assert result["arms"]["fp32"]["collisions"] == 4
    assert result["arms"]["int8"]["mean_decision_ms"] == 2.0
    assert result["paired_int8_minus_fp32"]["success"]["difference"] == 1.0
    assert len(result["per_seed"]) == 4


def test_aggregation_rejects_partial_duplicate_and_invalid_timings():
    rows = rows_fixture()
    for invalid in [rows[:-1], rows + [rows[0]], [dict(row, latency_mean_ms=float("nan")) for row in rows]]:
        with pytest.raises(ValueError):
            pq.aggregate(invalid, [0, 1], [1450000, 1450001])


def test_missing_training_evaluation_stops_before_output(tmp_path):
    with pytest.raises(ValueError, match="Finish training"):
        pq.run(tmp_path / "missing", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_existing_output_is_preserved_before_loading_study(tmp_path):
    out = tmp_path / "keep"
    out.mkdir()
    (out / "evidence.txt").write_text("keep")
    with pytest.raises(ValueError, match="already exists"):
        pq.run(tmp_path / "missing", out)
    assert (out / "evidence.txt").read_text() == "keep"


def test_archived_short_study_requires_explicit_integration_mode():
    root = Path(__file__).resolve().parents[1] / "contribution/results/local_smoke"
    with pytest.raises(ValueError, match="18,000"):
        pq.study_selection(root)
    frozen, selections = pq.study_selection(root, integration_test=True)
    assert len(selections) == 1
    assert selections[0]["variant"] == "conditional"
    assert selections[0]["selected_update"] == 100
    assert selections[0]["policy_sha256"] == frozen["selections"]["conditional/seed0"]["selected"]["policy_sha256"]


def test_benchmark_labels_synthetic_inputs(checkpoint, tmp_path):
    paths, _ = pq.export_pair(checkpoint, tmp_path / "exports")
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        results = pq.benchmark_pair(paths, repeats=3)
    finally:
        torch.set_num_threads(old)
    assert [r["batch"] for r in results] == [1, 128]
    assert all("synthetic" in r["input"] and r["fp32_median_ms"] > 0 and r["int8_median_ms"] > 0 for r in results)


def test_report_does_not_present_untrained_or_failed_policies_as_useful():
    rows = [r for r in rows_fixture() if r["seed"] == 0]
    spec = {"integration_test": True, "selections": [{"seed": 0, "selected_update": 0, "checkpoint": "initial/policy.pt"}],
            "courses": {"count": 2}}
    result = {"exports": [], "benchmarks": [], "navigation": pq.aggregate(rows, [0], [1450000, 1450001])}
    text = pq.report(spec, result)
    assert "initially untrained" in text
    assert "completed no course" in text
    assert "INTEGRATION TEST ONLY" in text
