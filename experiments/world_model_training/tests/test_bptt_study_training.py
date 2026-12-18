"""Training equivalence, controlled-arm separation, resume, and real-simulator smoke."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from dreamnav.bptt_consistency import VARIANTS
from dreamnav.bptt_study import critic_update, support_values, train_variant
from dreamnav.config import EnvConfig
from dreamnav.model import GRUWorldModel

FIXTURE = Path(__file__).parent / "fixtures" / "dream" / "challenge" / "train"
CONFIG = EnvConfig(scenario="challenge")


def make_world(tmp_path):
    torch.manual_seed(192)
    world = tmp_path / "world.pt"
    model = GRUWorldModel()
    torch.save({"model": model.state_dict(), "env_config": {}, "train_transitions": 0,
                "collision_a": 0.0, "collision_b": 0.0}, world)
    return world


def assert_tree_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_tree_equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_tree_equal(left, right)
    else:
        assert actual == expected


def run(output, world, variant="legacy", iterations=3, resume=False):
    return train_variant(CONFIG, output, world, [FIXTURE], variant=variant, seed=7,
                         n=8, horizon=4, iterations=iterations, device="cpu", threads=1,
                         checkpoint_iterations=(1, 2, 3), resume=resume, log_every=100)


def test_new_legacy_matches_old_trainer_actor_and_critic_after_three_updates(tmp_path, monkeypatch):
    from dreamnav import dream

    world = make_world(tmp_path)
    old_actor_class, old_critic_class = dream.PolicyMLP, dream.CriticMLP
    captured = {}

    def actor_factory():
        captured["policy"] = old_actor_class()
        return captured["policy"]

    def critic_factory():
        captured["critic"] = old_critic_class()
        return captured["critic"]

    monkeypatch.setattr(dream, "PolicyMLP", actor_factory)
    monkeypatch.setattr(dream, "CriticMLP", critic_factory)
    dream.train_bptt(CONFIG, tmp_path / "old", world, [FIXTURE], seed=7, subgoal=True,
                     iterations=3, n=8, horizon=4, device="cpu", grid_minutes=(), threads=1)
    result = run(tmp_path / "new", world)
    state = torch.load(tmp_path / "new" / "trainer_state.pt", weights_only=True)
    assert_tree_equal(state["policy"], captured["policy"].state_dict())
    assert_tree_equal(state["critic"], captured["critic"].state_dict())
    old_policy = torch.load(tmp_path / "old" / "ckpt-final" / "policy.pt", weights_only=True)
    new_policy = torch.load(tmp_path / "new" / "ckpt-final" / "policy.pt", weights_only=True)
    assert_tree_equal(new_policy, old_policy)
    assert result["complete"] and result["imagined_transitions"] == 3 * 8 * 4


def test_all_four_variants_have_identical_initial_parameters_and_first_actor_update(tmp_path):
    world = make_world(tmp_path)
    policies, initials, critics = [], [], []
    for variant in VARIANTS:
        out = tmp_path / variant
        result = run(out, world, variant=variant, iterations=1)
        state = torch.load(out / "trainer_state.pt", weights_only=True)
        policies.append(state["policy"])
        critics.append(state["critic"])
        initials.append(result["initial_parameters_sha256"])
    assert len(set(initials)) == 1
    for policy in policies[1:]:
        assert_tree_equal(policy, policies[0])
    # The intervention really reaches the critic, after the common actor update.
    assert any(not torch.equal(critics[0][key], critics[1][key]) for key in critics[0])


class SmallCritic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(44, 1)

    def forward(self, inputs):
        if not bool(torch.isfinite(inputs).all()):
            raise AssertionError("An unreachable poisoned state reached the critic")
        return self.linear(inputs).squeeze(-1)


@pytest.mark.parametrize("variant", ["weighted", "conditional_weighted"])
def test_empty_support_skips_adam_with_nonzero_momentum(tmp_path, variant):
    torch.manual_seed(4)
    critic = SmallCritic()
    optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
    inputs = torch.randn(4, 44)
    target = torch.arange(4.0)
    batch = torch.arange(4)
    first = critic_update(critic, optimizer, inputs, target, torch.ones(4), batch, variant)
    assert torch.isfinite(first)
    assert any(bool(state["exp_avg"].abs().sum() > 0) for state in optimizer.state.values())
    params_before = deepcopy(critic.state_dict())
    state_before = deepcopy(optimizer.state_dict())
    skipped = critic_update(critic, optimizer, inputs, target, torch.zeros(4), batch, variant)
    assert skipped is None
    assert_tree_equal(critic.state_dict(), params_before)
    assert_tree_equal(optimizer.state_dict(), state_before)


def test_weighted_value_and_optimizer_paths_never_read_unreachable_poison():
    torch.manual_seed(5)
    critic = SmallCritic()
    states = torch.randn(2, 2, 44)
    states[0, 1] = float("nan")
    states[1, 1] = float("inf")
    weights = torch.tensor([[1.0, 0.0], [0.5, 0.0]], dtype=torch.float64)
    values = support_values(critic, states, weights, weighted=True)
    assert torch.isfinite(values).all() and values[:, 1].tolist() == [0.0, 0.0]
    optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
    targets = torch.tensor([1.0, float("nan"), 2.0, float("inf")])
    loss = critic_update(critic, optimizer, states.reshape(-1, 44), targets, weights.flatten(),
                         torch.arange(4), "conditional_weighted")
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p).all() for p in critic.parameters())


def test_interrupted_resume_reproduces_continuous_actor_critic_optimizers_and_rng(tmp_path, monkeypatch):
    from dreamnav import bptt_study

    world = make_world(tmp_path)
    run(tmp_path / "continuous", world, variant="conditional_weighted")
    original_update = bptt_study.critic_update
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 21:  # Five epochs x four batches completed; iteration 1 was saved.
            raise RuntimeError("test interruption after first saved update")
        return original_update(*args, **kwargs)

    monkeypatch.setattr(bptt_study, "critic_update", interrupted)
    with pytest.raises(RuntimeError, match="test interruption"):
        run(tmp_path / "interrupted", world, variant="conditional_weighted")
    monkeypatch.setattr(bptt_study, "critic_update", original_update)
    result = run(tmp_path / "interrupted", world, variant="conditional_weighted", resume=True)
    assert result["complete"]
    continuous = torch.load(tmp_path / "continuous" / "trainer_state.pt", weights_only=True)
    resumed = torch.load(tmp_path / "interrupted" / "trainer_state.pt", weights_only=True)
    for key in ("policy", "critic", "policy_optimizer", "critic_optimizer", "generator_rng", "torch_rng"):
        assert_tree_equal(resumed[key], continuous[key])


def test_corrected_checkpoint_loads_in_existing_controller_and_flies_three_steps(tmp_path):
    from dreamnav.evaluate import evaluate
    from dreamnav.policy import load_policy

    world = make_world(tmp_path)
    output = tmp_path / "corrected"
    run(output, world, variant="conditional_weighted", iterations=1)
    policy_file = output / "ckpt-final" / "policy.pt"
    policy, mean, std, clip = load_policy(policy_file)
    assert policy(torch.zeros(2, 44)).shape == (2, 4)
    assert mean.shape == std.shape == (44,) and clip == 10.0
    result = evaluate(EnvConfig(scenario="challenge", max_steps=3), tmp_path / "flight", ["policy+subgoal"],
                      policy=policy_file, episodes=1, split="train", layout_offset=900_500)
    assert result["controllers"]["policy+subgoal"]["episodes"] == 1
    meta = json.loads((output / "ckpt-final" / "training.json").read_text())
    assert meta["variant"] == "conditional_weighted"
    assert meta["privileged"] == ["map A* path", "true position"]
