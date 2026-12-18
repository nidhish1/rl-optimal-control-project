"""Exercise conversion, portable safe reload and the actual planner interface."""
import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.model import GRUWorldModel, TransformerWorldModel, load_world_model
from dreamnav.planner import CEMPlanner
from dreamnav.quantization import (FORMAT, QGRU, QLinear, quantize_world_model,
                                  save_quantized_world_model)


@pytest.fixture
def source():
    torch.set_num_threads(1)
    torch.manual_seed(77)
    return GRUWorldModel(lead_steps=5).eval()


def test_conversion_preserves_source_and_all_prediction_heads(source):
    original = {key: tensor.clone() for key, tensor in source.state_dict().items()}
    quantized = quantize_world_model(source)
    assert isinstance(quantized.gru, QGRU)
    for name in ("encoder.0", "encoder.2", "delta", "collision", "lead"):
        assert isinstance(quantized.get_submodule(name), QLinear)
    for key, tensor in source.state_dict().items():
        torch.testing.assert_close(tensor, original[key], rtol=0, atol=0)
    assert isinstance(source.gru, torch.nn.GRU)
    with torch.inference_mode():
        obs, act = torch.randn(1, 44), torch.randn(1, 4)
        prediction, collision, hidden, lead = quantized.step(obs, act, return_lead=True)
        assert prediction.shape == (1, 44)
        assert collision.shape == lead.shape == (1,)
        assert hidden.shape == (1, 1, 128)
        outputs = quantized.step(obs.expand(128, -1), act.expand(128, -1),
                                 quantized.expand_hidden(hidden, 128, 10))
        assert outputs[0].shape == (128, 44)
        assert all(torch.isfinite(output).all() for output in outputs)
    assert next(quantized.parameters()).device.type == "cpu"
    assert sum(p.numel() for p in quantized.parameters()) == 0


@pytest.mark.parametrize("lead_steps", [None, 5])
def test_safe_checkpoint_roundtrip_and_standard_loader(tmp_path, lead_steps):
    torch.set_num_threads(1)
    source = GRUWorldModel(lead_steps=lead_steps).eval()
    quantized = quantize_world_model(source)
    path = tmp_path / "world-int8.pt"
    metadata = {"architecture": "gru", "lead_steps": lead_steps, "collision_a": .7,
                "collision_b": -2.4, "risk_threshold": .23, "train_transitions": 400242}
    save_quantized_world_model(path, quantized, metadata)
    payload = torch.load(path, weights_only=True)
    assert payload["quantization_format"] == FORMAT
    reloaded, recovered_metadata = load_world_model(path)
    assert recovered_metadata["collision_a"] == .7
    assert recovered_metadata["collision_b"] == -2.4
    assert recovered_metadata["risk_threshold"] == .23
    assert recovered_metadata["train_transitions"] == 400242
    with torch.inference_mode():
        obs, act, hidden = torch.randn(3, 7, 44), torch.randn(3, 7, 4), torch.randn(1, 3, 128)
        expected = quantized(obs, act, hidden, return_lead=lead_steps is not None)
        actual = reloaded(obs, act, hidden, return_lead=lead_steps is not None)
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    with pytest.raises(ValueError, match="CPU"):
        load_world_model(path, device="cuda")


def test_quantized_model_runs_unchanged_cem_planner(source):
    model = quantize_world_model(source)
    config = MPCConfig(horizon=3, candidates=8, elites=2, iterations=2)
    planner = CEMPlanner(model, EnvConfig(), config, calibration=[(.7, -2.4)])
    observation = np.zeros(44, dtype=np.float32)
    observation[:32], observation[41] = 3., 1.
    action = planner.act(observation)
    assert action.shape == (4,)
    assert np.isfinite(action).all()
    planner.observe_transition(observation, action)
    assert planner.hidden.shape == (1, 1, 128)
    assert np.isfinite(planner.act(observation)).all()


def test_transformer_is_rejected_explicitly():
    with pytest.raises(ValueError, match="GRU"):
        quantize_world_model(TransformerWorldModel())
