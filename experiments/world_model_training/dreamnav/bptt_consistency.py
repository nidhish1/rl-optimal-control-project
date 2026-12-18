"""Survival-consistent critic targets for the frozen-model BPTT experiment.

The existing actor objective uses prefix survival ``w[t]``: the probability
that a trajectory reaches state t. A conditional value V(s_t) instead needs
``c[t] = P(reach t+1 | reach t)`` in its Bellman recursion. Multiplying by
w[t+1] at every recursion discounts the same earlier risk more than once.

The four variants change only the critic:

* legacy: original targets and ordinary mean squared error;
* conditional: per-step continuation targets and ordinary mean squared error;
* weighted: original targets and prefix-survival-weighted squared error;
* conditional_weighted: both changes.

Weighting is an experimental choice, separate from correcting continuation.
Weights are detached prefix probabilities, with no gamma factor. The actor,
world model, reward, soft arrival rule, optimizer and rollout horizon are
unchanged. ``rollout`` calls the original implementation directly.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

VARIANTS = ("legacy", "conditional", "weighted", "conditional_weighted")


def _variant(variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown critic variant {variant!r}; choose one of {VARIANTS}")
    return variant


def uses_conditional_targets(variant):
    return _variant(variant) in ("conditional", "conditional_weighted")


def uses_support_weights(variant):
    return _variant(variant) in ("weighted", "conditional_weighted")


def _shape_check(rewards, values, continuation):
    if rewards.ndim < 1 or rewards.shape[0] < 1:
        raise ValueError("rewards must have at least one time step")
    if values.shape != (rewards.shape[0] + 1, *rewards.shape[1:]):
        raise ValueError("values must have shape [H+1, ...] for rewards [H, ...]")
    if continuation.shape != rewards.shape:
        raise ValueError("continuations must have the same shape as rewards [H, ...]")


def _discounts(gamma, lam):
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be finite and between 0 and 1")
    if not math.isfinite(lam) or not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be finite and between 0 and 1")


@torch.no_grad()
def continuation_from_weights(weights):
    """Recover detached per-step continuation from prefix probabilities.

    ``weights`` has shape [H+1, ...] and must be finite, nonnegative and
    nonincreasing along time. These properties hold for the existing BPTT
    rollout. No epsilon clamp is applied: a tiny but nonzero prefix still
    gives the correct conditional probability. A zero prefix denotes an
    unreachable state; its continuation is defined as zero. This convention
    cannot change an earlier reachable state's return.

    This helper does not synchronously scan tensor values, to avoid adding a
    device synchronization to every training iteration. Shape validation is
    immediate; callers producing their own weights must enforce the contract.
    """
    if weights.ndim < 1 or weights.shape[0] < 2:
        raise ValueError("weights must have shape [H+1, ...], with H >= 1")
    prefix, following = weights[:-1].detach(), weights[1:].detach()
    reachable = prefix > 0
    denominator = torch.where(reachable, prefix, torch.ones_like(prefix))
    return torch.where(reachable, following / denominator, torch.zeros_like(prefix))


@torch.no_grad()
def td_lambda_targets(rewards, values, continuations, gamma=0.99, lam=0.95):
    """Conditional TD(lambda) returns, with one continuation factor per step.

    Inputs: rewards [H, ...], values [H+1, ...], continuations [H, ...].
    The last target is r[H-1] + gamma*c[H-1]*V[H]. Earlier targets use
    r[t] + gamma*c[t]*((1-lam)*V[t+1] + lam*G[t+1]).

    A hard terminal c[t]=0 blocks a poisoned (NaN/Inf) future before
    multiplication. Lambda endpoints also avoid reading unused values.
    Targets never carry gradients into either the actor or the critic.
    """
    _shape_check(rewards, values, continuations)
    _discounts(gamma, lam)
    if gamma == 0.0:
        return rewards.detach().clone()
    result = [None] * rewards.shape[0]
    mix = values[-1]
    for t in reversed(range(rewards.shape[0])):
        factor = continuations[t]
        safe_mix = torch.where(factor > 0, mix, torch.zeros_like(mix))
        result[t] = rewards[t] + gamma * factor * safe_mix
        if lam == 1.0:
            mix = result[t]
        elif lam == 0.0:
            mix = values[t]
        else:
            mix = (1 - lam) * values[t] + lam * result[t]
    return torch.stack(result)


@torch.no_grad()
def targets(rewards, values, weights, variant="legacy", gamma=0.99, lam=0.95):
    """Choose the target definition for one arm of the 2x2 experiment.

    Legacy arithmetic deliberately matches dream.td_lambda_targets exactly,
    including its cumulative-survival semantics. Do not use that branch as a
    reference for the correctness of conditional returns.
    """
    conditional = uses_conditional_targets(variant)
    if weights.shape != values.shape:
        raise ValueError("weights and values must both have shape [H+1, ...]")
    _shape_check(rewards, values, weights[1:])
    _discounts(gamma, lam)
    if conditional:
        return td_lambda_targets(rewards, values, continuation_from_weights(weights), gamma, lam)
    # Preserve the original operation order for a reproducible baseline.
    horizon = rewards.shape[0]
    result = [None] * horizon
    mix = values[horizon]
    for k in reversed(range(horizon)):
        result[k] = rewards[k] + gamma * weights[k + 1] * mix
        mix = (1 - lam) * values[k] + lam * result[k]
    return torch.stack(result)


def critic_loss(predictions, target_values, support_weights=None, variant="legacy"):
    """Ordinary MSE or detached prefix-survival-weighted MSE.

    All arrays have the same arbitrary shape (usually a flattened minibatch).
    Weighted MSE divides by the sum of weights, not by the batch size. If no
    row has positive support it returns a differentiable zero. Zero-support
    prediction/target values are replaced before subtraction, so NaN/Inf in
    an unreachable row cannot poison this loss.

    The training loop should additionally exclude zero-support rows BEFORE
    feeding states to the critic: masking an output cannot undo NaNs already
    introduced inside a neural network by a poisoned input. It must skip an
    all-zero-support optimizer update because Adam momentum can still move
    parameters when the current gradient is zero.
    """
    weighted = uses_support_weights(variant)
    if predictions.shape != target_values.shape:
        raise ValueError("predictions and target_values must have the same shape")
    target_values = target_values.detach()
    if not weighted:
        return F.mse_loss(predictions, target_values)
    if support_weights is None or support_weights.shape != predictions.shape:
        raise ValueError("weighted variants need support_weights with the prediction shape")
    weights = support_weights.detach()
    reachable = weights > 0
    safe_predictions = torch.where(reachable, predictions, torch.zeros_like(predictions))
    safe_targets = torch.where(reachable, target_values, torch.zeros_like(target_values))
    error = (safe_predictions - safe_targets).square()
    total = weights.sum()
    denominator = torch.where(total > 0, total, torch.ones_like(total))
    return (weights * error).sum() / denominator


def rollout(*args, **kwargs):
    """Original BPTT actor rollout plus explicit critic bookkeeping.

    The original code already returns FP64 cumulative survival weights.
    Recovering conditional factors from their ratios avoids copying its
    delicate model/subgoal/gradient implementation. The original objective,
    states, rewards and weights are returned without modification.
    """
    from .dream import bptt_rollout

    out = bptt_rollout(*args, **kwargs)
    out["continuations"] = continuation_from_weights(out["weights"])
    out["critic_weights"] = out["weights"][:-1].detach()
    return out
