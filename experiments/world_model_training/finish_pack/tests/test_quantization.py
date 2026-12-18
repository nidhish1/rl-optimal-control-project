"""Actual CPU quantization tests; no mocked quantized operators."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


MODULE = Path(__file__).resolve().parents[1] / "dreamnav_finish/quantization.py"
spec = importlib.util.spec_from_file_location("tested_static_quantization", MODULE)
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(44, 256), nn.Tanh(), nn.Linear(256, 256),
                                 nn.Tanh(), nn.Linear(256, 4), nn.Tanh())

    def forward(self, x):
        return self.net(x)


class QuantizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.engine = q.select_engine()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        torch.manual_seed(426)
        self.teacher = Policy().eval()
        self.observations = torch.randn(256, 44)
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def convert(self):
        prepared = q.prepare_actor(self.teacher, self.engine)
        q.calibrate(prepared, self.observations)
        return torch.ao.quantization.convert(prepared, inplace=False).eval()

    def test_static_executes_quantized_activations_and_reloads_exactly(self):
        original = copy.deepcopy(self.teacher.state_dict())
        converted = self.convert()
        proof = q.check_static_execution(converted, self.observations[:11])
        self.assertEqual(proof["static_linear_layers"], 3)
        self.assertTrue(all(r["input_dtype"] == "torch.quint8" for r in proof["execution_trace"]))
        p = self.root / "ptq.pt"
        mean, std = torch.linspace(-1, 1, 44), torch.linspace(.1, 3, 44)
        q.save_static(p, converted, mean, std, 10.0, self.engine, "static_ptq", "7" * 64)
        loaded, actual_mean, actual_std, clip = q.load_static(p)
        with torch.inference_mode():
            self.assertTrue(torch.equal(converted(self.observations), loaded(self.observations)))
        self.assertTrue(torch.equal(mean, actual_mean))
        self.assertTrue(torch.equal(std, actual_std))
        self.assertEqual(clip, 10.0)
        for name, tensor in original.items():
            self.assertTrue(torch.equal(self.teacher.state_dict()[name], tensor))

    def test_fake_and_dynamic_modules_cannot_masquerade_as_static(self):
        prepared = q.prepare_actor(self.teacher, self.engine, qat=True)
        with self.assertRaisesRegex(ValueError, "converted static"):
            q.check_static_execution(prepared, self.observations[:4])
        prepared = q.StaticActor(self.teacher)
        prepared.blocks[0].linear = torch.ao.quantization.quantize_dynamic(
            nn.Sequential(copy.deepcopy(self.teacher.net[0])), {nn.Linear})[0]
        with self.assertRaisesRegex(ValueError, "converted static"):
            q.check_static_execution(prepared, self.observations[:4])

    def test_rejects_corrupted_checkpoint_normalization(self):
        converted = self.convert()
        path = self.root / "bad.pt"
        q.save_static(path, converted, torch.zeros(44), torch.ones(44), 10.0,
                      self.engine, "static_ptq", "a" * 64)
        payload = torch.load(path, weights_only=True)
        payload["std"][3] = 0
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "normalization"):
            q.load_static(path)

    def test_qat_recovery_restores_optimizer_observers_and_rng(self):
        settings = dict(q.DEFAULTS, qat_updates=6, qat_batch=32,
                        qat_freeze_observers_at=3, qat_checkpoint_every=2)
        identity = {"fixture": "deterministic-recovery"}
        x = self.observations
        full, full_info = q.qat_train(copy.deepcopy(self.teacher), x[:64], x[64:192], x[192:],
                                      self.engine, settings, self.root / "full", identity, 2)
        class Interrupt(Exception):
            pass
        def interrupt(seed, update):
            if update == 4:
                raise Interrupt("simulate wall-time termination after committed recovery")
        with self.assertRaises(Interrupt):
            q.qat_train(copy.deepcopy(self.teacher), x[:64], x[64:192], x[192:], self.engine,
                         settings, self.root / "resume", identity, 2, interrupt)
        resumed, resumed_info = q.qat_train(copy.deepcopy(self.teacher), x[:64], x[64:192], x[192:],
                                            self.engine, settings, self.root / "resume", identity, 2)
        with torch.inference_mode():
            self.assertTrue(torch.equal(full(x), resumed(x)))
        self.assertEqual(full_info["last_minibatch_action_mse"], resumed_info["last_minibatch_action_mse"])
        for a, b in zip(full.blocks, resumed.blocks):
            self.assertTrue(torch.equal(a.linear.weight().int_repr(), b.linear.weight().int_repr()))
            self.assertEqual(a.linear.scale, b.linear.scale)
        self.assertGreater(resumed_info["nonzero_gradient_updates"], 0)

    def test_qat_recovery_rejects_changed_source(self):
        settings = dict(q.DEFAULTS, qat_updates=2, qat_batch=32,
                        qat_freeze_observers_at=1, qat_checkpoint_every=1)
        x = self.observations
        q.qat_train(self.teacher, x[:64], x[64:192], x[192:], self.engine, settings,
                     self.root / "resume", {"hash": "first"}, 0)
        with self.assertRaisesRegex(ValueError, "identity/settings changed"):
            q.qat_train(self.teacher, x[:64], x[64:192], x[192:], self.engine, settings,
                         self.root / "resume", {"hash": "changed"}, 0)

    def test_qat_student_still_trains_when_teacher_is_already_frozen(self):
        self.teacher.requires_grad_(False)
        settings = dict(q.DEFAULTS, qat_updates=2, qat_batch=32,
                        qat_freeze_observers_at=1, qat_checkpoint_every=1)
        x = self.observations
        _, record = q.qat_train(self.teacher, x[:64], x[64:192], x[192:], self.engine,
                                 settings, self.root / "frozen_teacher", {"frozen": True}, 0)
        self.assertEqual(record["nonzero_gradient_updates"], 2)
        self.assertTrue(all(not p.requires_grad for p in self.teacher.parameters()))

    def test_sampled_training_groups_are_disjoint_and_reproducible(self):
        windows = SimpleNamespace(starts=np.arange(1000), fed=np.arange(44000).reshape(1000, 44),
                                  layout_id=np.arange(1000), episode=np.arange(1000), step=np.zeros(1000))
        settings = dict(q.DEFAULTS, calibration_samples=100, qat_samples=200, diagnostic_samples=100)
        first, second = q._input_arrays(windows, settings), q._input_arrays(windows, settings)
        self.assertTrue(np.array_equal(first["flat_index"], second["flat_index"]))
        self.assertEqual(len(np.unique(first["flat_index"])), 400)
        self.assertEqual(np.bincount(first["group"]).tolist(), [100, 200, 100])
        windows.layout_id[10] = 1460000
        with self.assertRaisesRegex(ValueError, "non-training course"):
            q._input_arrays(windows, settings)

    def test_course_overlap_rejected_even_if_old_job_used_custom_range(self):
        (self.root / "data").mkdir()
        (self.root / "data/planned-ranges.json").write_text("[]")
        frozen = {"development_spec": {"layout_ids": [1430000]}, "final_spec": {"layout_ids": [1440000]}}
        courses = q.validate_courses(self.root, frozen, q.DEFAULTS, {0, 20})
        self.assertEqual(courses, list(range(1460000, 1460050)))
        prior = self.root / "runs/policy-quantization/old"
        prior.mkdir(parents=True)
        (prior / "spec.json").write_text(json.dumps({"courses": {"layout_ids": [1460010]}}))
        with self.assertRaisesRegex(ValueError, "already used"):
            q.validate_courses(self.root, frozen, q.DEFAULTS, {0, 20})

    def test_calibration_never_accepts_invalid_observations(self):
        prepared = q.prepare_actor(self.teacher, self.engine)
        bad = self.observations.clone()
        bad[0, 3] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            q.calibrate(prepared, bad)

    def test_artifact_modification_detected(self):
        path = self.root / "evidence.json"
        q.write_json(path, {"true": 42})
        saved = q.file_record(path)
        q.verify_record(path, saved)
        path.write_text("corrupted")
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            q.verify_record(path, saved)

    def test_inconsistent_flight_outcome_rejected(self):
        row = {"return": 10, "gp": 1.0, "path_length_m": 5, "duration_s": 3,
               "latency_mean_ms": .1, "latency_p95_ms": .2, "deadline_miss_fraction": 0,
               "decisions": 30, "success": True, "collision": True, "timeout": False}
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            q.validate_row(row)

    def test_only_complete_triplets_commit_and_retry_preserves_partial_evidence(self):
        paths = {}
        for arm in q.ARMS:
            paths[arm] = self.root / (arm + ".pt")
            paths[arm].write_bytes(arm.encode())
        selection = {"seed": 0, "checkpoint": str(paths["fp32"])}
        output = self.root / "flight_output"
        output.mkdir()
        calls = []
        def flight(source, exported, arm, config, course):
            calls.append(arm)
            row = {"layout_id": course, "arm": arm, "return": 1.0, "gp": .1,
                   "path_length_m": 1.0, "duration_s": .3, "latency_mean_ms": .1,
                   "latency_p95_ms": .1, "deadline_miss_fraction": 0.0, "decisions": 3,
                   "success": False, "collision": False, "timeout": True}
            raw = {"trajectory": np.zeros((4, 3)), "decision_ms": np.ones(3) * .1,
                   "actions": np.zeros((3, 4))}
            return row, raw
        def interrupted(source, exported, arm, config, course):
            if arm == "static_ptq":
                raise RuntimeError("simulated interruption")
            return flight(source, exported, arm, config, course)
        with patch.object(q, "fly_policy", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                q.evaluate_triplet(selection, paths, None, 1460000, q.ARMS, output, "spec")
        self.assertFalse((output / "flights/seed0_course1460000.json").exists())
        self.assertEqual(len(list((output / "attempts").glob("*/fp32.json"))), 1)
        with patch.object(q, "fly_policy", side_effect=flight):
            rows = q.evaluate_triplet(selection, paths, None, 1460000, q.ARMS, output, "spec")
        self.assertEqual(len(rows), 3)
        self.assertEqual(calls, ["fp32", "fp32", "static_ptq", "qat_int8"])
        self.assertEqual(len(list((output / "attempts").glob("*/fp32.json"))), 1)
        with patch.object(q, "fly_policy", side_effect=AssertionError("completed triplet was rerun")):
            self.assertEqual(q.evaluate_triplet(selection, paths, None, 1460000, q.ARMS, output, "spec"), rows)


if __name__ == "__main__":
    unittest.main()
