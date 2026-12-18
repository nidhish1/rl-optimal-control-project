"""Check that moving preprocessing to CPU setup preserves the training data."""
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav import training_cache
from dreamnav.bptt_study import train_variant
from dreamnav.config import EnvConfig
from dreamnav.dream import NAMES, StartWindows


ROOT = Path(__file__).resolve().parents[1]
DATA = [ROOT / "tests/fixtures/dream/challenge/train"]
WORLD = ROOT / "runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt"


def test_cached_arrays_and_first_policy_updates_are_identical(tmp_path):
    cache = tmp_path / "windows.pt"
    training_cache.prepare_windows(cache, DATA)
    fresh = StartWindows(DATA, subgoal=True)
    loaded = training_cache.load_windows(cache, DATA)
    for name in NAMES:
        np.testing.assert_array_equal(getattr(fresh, name), getattr(loaded, name))
    settings = dict(config=EnvConfig(scenario="challenge"), world=WORLD, data=DATA,
                    variant="conditional", seed=2, n=8, horizon=3, iterations=2,
                    device="cpu", threads=1, checkpoint_iterations=(0, 2), log_every=1)
    train_variant(output=tmp_path / "fresh", **settings)
    train_variant(output=tmp_path / "cached", windows_cache=cache, **settings)
    a = torch.load(tmp_path / "fresh/trainer_state.pt", weights_only=True)
    b = torch.load(tmp_path / "cached/trainer_state.pt", weights_only=True)
    for kind in ("policy", "critic"):
        for key in a[kind]:
            assert torch.equal(a[kind][key], b[kind][key])


def test_changed_data_and_preprocessing_are_rejected(tmp_path, monkeypatch):
    cache = tmp_path / "windows.pt"
    training_cache.prepare_windows(cache, DATA)
    with pytest.raises(ValueError, match="training data changed"):
        training_cache.load_windows(cache, DATA, expected_data_hash="different")
    original = training_cache.preprocessing_identity()
    monkeypatch.setattr(training_cache, "preprocessing_identity", lambda: {**original, "dream.py": "different"})
    with pytest.raises(ValueError, match="preprocessing code changed"):
        training_cache.load_windows(cache, DATA)


def test_corrupt_cache_rejected_and_matching_cache_reused(tmp_path):
    cache = tmp_path / "windows.pt"
    first = training_cache.prepare_windows(cache, DATA)
    assert training_cache.prepare_windows(cache, DATA) == first
    with cache.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="file-identity"):
        training_cache.load_windows(cache, DATA)


def test_interrupted_preparation_recovers_without_losing_previous_file(tmp_path):
    cache = tmp_path / "windows.pt"
    training_cache.prepare_windows(cache, DATA)
    old_bytes = cache.read_bytes()
    cache.with_suffix(".json").unlink()
    training_cache.prepare_windows(cache, DATA)
    assert training_cache.load_windows(cache, DATA).starts.size > 0
    backups = list(tmp_path.glob("previous-cache-*/windows.pt"))
    assert len(backups) == 1 and backups[0].read_bytes() == old_bytes


def test_recovery_between_selection_checkpoints_preserves_training(tmp_path, monkeypatch):
    import dreamnav.bptt_study as study
    options = dict(config=EnvConfig(scenario="challenge"), world=WORLD, data=DATA,
                   variant="conditional", seed=3, n=8, horizon=3, iterations=6,
                   device="cpu", threads=1, checkpoint_iterations=(0, 6), log_every=1, resume_every=2)
    study.train_variant(output=tmp_path / "continuous", **options)
    original = study.rollout
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated job interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(study, "rollout", interrupted)
    with pytest.raises(RuntimeError, match="simulated job interruption"):
        study.train_variant(output=tmp_path / "resumed", **options)
    assert not (tmp_path / "resumed/ckpt-i000002").exists()
    saved = torch.load(tmp_path / "resumed/trainer_state.pt", weights_only=True)
    assert saved["iteration"] == 2
    monkeypatch.setattr(study, "rollout", original)
    study.train_variant(output=tmp_path / "resumed", resume=True, **options)
    a = torch.load(tmp_path / "continuous/trainer_state.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed/trainer_state.pt", weights_only=True)
    for kind in ("policy", "critic"):
        for key in a[kind]:
            assert torch.equal(a[kind][key], b[kind][key])
