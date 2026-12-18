"""Independent Bellman oracles and actor-preserving integration checks."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.bptt_consistency import (
    VARIANTS,
    continuation_from_weights,
    critic_loss,
    rollout,
    targets,
    td_lambda_targets,
)


def original_target_function():
    # Execute the actual unchanged source without importing simulator packages.
    # This is a baseline-compatibility check, not the mathematical oracle below.
    path = Path(__file__).parents[1] / "dreamnav" / "dream.py"
    parsed = ast.parse(path.read_text())
    function = next(node for node in parsed.body
                    if isinstance(node, ast.FunctionDef) and node.name == "td_lambda_targets")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["td_lambda_targets"]


def enumerated_lambda_returns(rewards, values, continuation, gamma, lam):
    """Independent forward enumeration of every n-step return, then lambda mixture."""
    r, v, c = map(np.asarray, (rewards, values, continuation))
    out = np.empty_like(r, dtype=np.float64)
    horizon = len(r)
    for start in range(horizon):
        count = horizon - start
        returns = []
        for n in range(1, count + 1):
            value = np.zeros_like(r[start], dtype=np.float64)
            prefix = np.ones_like(r[start], dtype=np.float64)
            for j in range(n):
                value += gamma ** j * prefix * r[start + j]
                prefix *= c[start + j]
            value += gamma ** n * prefix * v[start + n]
            returns.append(value)
        mixture = sum((1 - lam) * lam ** (n - 1) * returns[n - 1]
                      for n in range(1, count))
        out[start] = mixture + lam ** (count - 1) * returns[-1]
    return out


def test_reproduces_proven_actor_critic_inconsistency_and_corrects_it():
    rewards = torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64)
    values = torch.zeros(4, 1, dtype=torch.float64)
    weights = torch.tensor([[1.0], [0.5], [0.25], [0.125]], dtype=torch.float64)
    legacy = targets(rewards, values, weights, "legacy", gamma=1.0, lam=1.0)
    corrected = targets(rewards, values, weights, "conditional", gamma=1.0, lam=1.0)
    actor = (weights[:-1] * rewards).sum(0)
    assert legacy[:, 0].tolist() == [0.125, 0.25, 1.0]
    assert corrected[:, 0].tolist() == [0.25, 0.5, 1.0]
    assert torch.equal(corrected[0], actor)


@pytest.mark.parametrize("lam", [0.0, 0.37, 0.95, 1.0])
def test_conditional_targets_match_independent_enumerated_n_step_returns(lam):
    rewards = np.array([[0.7, -1.0], [1.2, 3.0], [-0.4, 2.0], [4.0, -0.5]])
    values = np.array([[9.0, 8.0], [1.1, 2.2], [3.3, -4.4], [-0.8, 0.6], [5.5, 6.6]])
    continuation = np.array([[0.9, 0.8], [0.4, 0.0], [0.2, 0.7], [0.75, 0.3]])
    expected = enumerated_lambda_returns(rewards, values, continuation, gamma=0.93, lam=lam)
    actual = td_lambda_targets(torch.tensor(rewards), torch.tensor(values), torch.tensor(continuation),
                               gamma=0.93, lam=lam)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-12, atol=1e-12)


def test_small_nonzero_prefix_is_not_destroyed_by_an_epsilon_clamp():
    weights = torch.tensor([1.0, 1e-60, 5e-61, 1e-61], dtype=torch.float64)
    actual = continuation_from_weights(weights)
    torch.testing.assert_close(actual, torch.tensor([1e-60, 0.5, 0.2], dtype=torch.float64),
                               rtol=1e-14, atol=0.0)


def test_zero_prefix_has_finite_zero_continuation_and_no_gradient():
    weights = torch.tensor([1.0, 0.6, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    actual = continuation_from_weights(weights)
    assert actual.tolist() == [0.6, 0.0, 0.0]
    assert not actual.requires_grad


def test_hard_terminal_blocks_poisoned_future_before_multiplication():
    rewards = torch.tensor([[3.0], [float("nan")]], dtype=torch.float64)
    values = torch.tensor([[0.0], [float("nan")], [float("inf")]], dtype=torch.float64)
    continuation = torch.tensor([[0.0], [0.0]], dtype=torch.float64)
    actual = td_lambda_targets(rewards, values, continuation, gamma=0.99, lam=0.95)
    assert actual[0, 0].item() == 3.0


def test_lambda_one_does_not_read_irrelevant_intermediate_bootstrap_values():
    rewards = torch.tensor([1.0, 2.0], dtype=torch.float64)
    values = torch.tensor([float("nan"), float("nan"), 4.0], dtype=torch.float64)
    continuation = torch.tensor([0.5, 0.25], dtype=torch.float64)
    actual = td_lambda_targets(rewards, values, continuation, gamma=1.0, lam=1.0)
    assert actual.tolist() == [2.5, 3.0]


def test_zero_discount_ignores_all_future_values():
    rewards = torch.tensor([1.0, 2.0])
    values = torch.full((3,), float("nan"))
    actual = td_lambda_targets(rewards, values, torch.ones(2), gamma=0.0)
    assert torch.equal(actual, rewards)


@pytest.mark.parametrize("variant", ["legacy", "weighted"])
def test_legacy_target_equation_is_bit_identical_to_actual_old_source(variant):
    generator = torch.Generator().manual_seed(92)
    rewards = torch.randn(16, 7, generator=generator, dtype=torch.float64)
    values = torch.randn(17, 7, generator=generator, dtype=torch.float64)
    continuation = torch.rand(16, 7, generator=generator, dtype=torch.float64)
    weights = torch.cat([torch.ones(1, 7), continuation.cumprod(0)], 0)
    old = original_target_function()(rewards, values, weights, gamma=0.99, lam=0.95)
    new = targets(rewards, values, weights, variant=variant)
    assert torch.equal(old, new)


@pytest.mark.parametrize("variant", ["conditional", "conditional_weighted"])
def test_target_toggle_is_independent_of_weighting_toggle(variant):
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.0], [3.0], [8.0], [2.0]])
    weights = torch.tensor([[1.0], [0.4], [0.12], [0.06]])
    expected = td_lambda_targets(rewards, values, continuation_from_weights(weights))
    assert torch.equal(targets(rewards, values, weights, variant), expected)


def test_weighted_loss_uses_detached_prefix_support_without_gamma():
    prediction = torch.tensor([1.0, 3.0], dtype=torch.float64, requires_grad=True)
    target = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    prefix = torch.tensor([1.0, 0.5], dtype=torch.float64, requires_grad=True)
    actual = critic_loss(prediction, target, prefix, variant="weighted")
    assert actual.item() == pytest.approx((1.0 + 0.5 * 9.0) / 1.5)
    actual.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([2 / 1.5, 3 / 1.5], dtype=torch.float64))
    assert prefix.grad is None and target.grad is None


@pytest.mark.parametrize("variant", ["weighted", "conditional_weighted"])
def test_unreachable_poison_cannot_affect_weighted_loss_or_gradient(variant):
    prediction = torch.tensor([2.0, float("nan"), float("inf")], requires_grad=True)
    target = torch.tensor([0.0, float("nan"), float("inf")])
    prefix = torch.tensor([0.5, 0.0, 0.0])
    loss = critic_loss(prediction, target, prefix, variant)
    assert loss.item() == 4.0
    loss.backward()
    assert prediction.grad.tolist() == [4.0, 0.0, 0.0]


def test_empty_support_returns_differentiable_zero():
    prediction = torch.tensor([float("nan"), 2.0], requires_grad=True)
    loss = critic_loss(prediction, torch.tensor([float("inf"), 6.0]), torch.zeros(2), "weighted")
    assert loss.item() == 0.0
    loss.backward()
    assert prediction.grad.tolist() == [0.0, 0.0]


@pytest.mark.parametrize("variant", ["legacy", "conditional"])
def test_unweighted_loss_is_exact_original_mse(variant):
    prediction, target = torch.tensor([1.0, 3.0]), torch.tensor([0.5, 2.0])
    actual = critic_loss(prediction, target, torch.tensor([1.0, 0.2]), variant)
    assert torch.equal(actual, torch.nn.functional.mse_loss(prediction, target))


def test_targets_stop_all_bootstrap_gradients():
    rewards = torch.ones(3, 2, requires_grad=True)
    values = torch.ones(4, 2, requires_grad=True)
    weights = torch.ones(4, 2, requires_grad=True)
    for variant in VARIANTS:
        assert not targets(rewards, values, weights, variant).requires_grad


def test_shape_and_variant_errors_are_explicit():
    with pytest.raises(ValueError, match="weights must"):
        continuation_from_weights(torch.ones(1, 3))
    with pytest.raises(ValueError, match="values must"):
        td_lambda_targets(torch.ones(3, 2), torch.ones(3, 2), torch.ones(3, 2))
    with pytest.raises(ValueError, match="unknown critic variant"):
        targets(torch.ones(3, 2), torch.ones(4, 2), torch.ones(4, 2), "typo")
    with pytest.raises(ValueError, match="support_weights"):
        critic_loss(torch.ones(2), torch.zeros(2), variant="weighted")


def test_wrapper_preserves_original_actor_values_and_policy_gradients():
    # This is the integration gate. Pure mathematical tests above need only torch.
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("gym_pybullet_drones")
    pytest.importorskip("pybullet")
    from dreamnav.config import EnvConfig
    from dreamnav.dream import bptt_rollout as original_rollout
    from dreamnav.model import GRUWorldModel
    from dreamnav.policy import CriticMLP, PolicyMLP

    torch.manual_seed(73)
    torch.set_num_threads(1)
    model, actor, critic = GRUWorldModel(), PolicyMLP(), CriticMLP()
    nrows = 12
    fed = torch.zeros(nrows, 44)
    fed[:, :32] = 2.0
    fed[:, 41] = 2.0
    windows = {"fed": fed, "actions": torch.zeros(nrows, 4),
               "position": torch.zeros(nrows, 3, dtype=torch.float64),
               "waypoint": torch.tensor([[2.0, 0.0, 0.0]], dtype=torch.float64).repeat(nrows, 1),
               "arc": torch.zeros(nrows, dtype=torch.float64)}
    args = (actor, critic, model, windows, torch.tensor([5, 8]), EnvConfig(), (0.0, 0.0),
            False, 4, 0.99, torch.zeros(44), torch.ones(44))
    baseline = original_rollout(*args)
    (-baseline["objective"].mean()).backward()
    expected_grad = torch.cat([p.grad.flatten().clone() for p in actor.parameters()])
    actor.zero_grad(set_to_none=True)
    wrapped = rollout(*args)
    (-wrapped["objective"].mean()).backward()
    actual_grad = torch.cat([p.grad.flatten() for p in actor.parameters()])
    for name in ("objective", "states", "rewards", "weights"):
        assert torch.equal(baseline[name], wrapped[name]), name
    assert torch.equal(expected_grad, actual_grad)
    assert torch.equal(wrapped["critic_weights"], wrapped["weights"][:-1])
    continuation = wrapped["continuations"]
    torch.testing.assert_close(continuation, torch.full_like(continuation, 0.5), rtol=0.0, atol=1e-12)
    with torch.no_grad():
        # Use the same [N,44] FP32 GEMM shape as the actor's tail value.
        # Flattening time into a larger batch changes FP32 reduction rounding.
        values = torch.stack([critic(state) for state in wrapped["states"]])
        corrected = targets(wrapped["rewards"], values, wrapped["weights"], "conditional", lam=1.0)
    torch.testing.assert_close(corrected[0], wrapped["objective"], rtol=1e-12, atol=1e-12)
