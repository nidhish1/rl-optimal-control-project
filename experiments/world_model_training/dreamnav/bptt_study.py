"""A reproducible four-arm investigation of frozen-GRU critic consistency.

Run ``python -m dreamnav.bptt_study --help``.  The historical trainer and actor
rollout are preserved.  This module supplies matched training, diagnostics,
resumable checkpoints, and the command-line entry point for the study.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from .bptt_consistency import VARIANTS, critic_loss, rollout, targets, uses_support_weights
from .config import EnvConfig, config_dict, save_json

DEFAULT_GRID = (0, 250, 500, 1000, 2000, 4000, 8000, 12000, 18000)
DEFAULT_WORLD = "runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt"
DEFAULT_DATA = ("data/flights-challenge/train", "data/mpc-train-challenge/train")
LOG_COLUMNS = (
    "iteration", "imagined_transitions", "wall_seconds", "training_seconds",
    "rollout_seconds", "update_seconds", "actor_loss", "critic_loss",
    "survival_at_horizon", "zero_support_fraction", "mean_prefix_weight",
    "critic_effective_samples", "target_difference_abs_mean", "critic_steps_skipped",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_identity():
    root = Path(__file__).parent
    rows = [{"name": p.name, "sha256": sha256_file(p)} for p in sorted(root.glob("*.py"))]
    return _identity(rows), rows


def data_identity(directories):
    """Hash actual episode bytes, in their training-loader order, not just manifests."""
    rows = []
    for index, directory in enumerate(directories):
        directory = Path(directory)
        if directory.name != "train":
            raise ValueError(f"Policy starts must be a train split: {directory}")
        files = sorted(directory.glob("episode-*.npz"))
        if not files:
            raise ValueError(f"No episode files in {directory}. Attach the supplied datasets first.")
        manifest = directory / "manifest.json"
        if manifest.exists():
            meta = json.loads(manifest.read_text())
            if meta.get("split", "train") != "train" or meta.get("eval_only", False):
                raise ValueError(f"Evaluation-only data cannot be used for policy training: {directory}")
            rows.append({"source_index": index, "file": "manifest.json", "sha256": sha256_file(manifest)})
        for path in files:
            rows.append({"source_index": index, "file": path.name, "sha256": sha256_file(path)})
    return _identity(rows), rows


def parameter_identity(*models):
    digest = hashlib.sha256()
    for model in models:
        for name, value in model.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def support_values(critic, states, prefix_weights, weighted):
    """Never pass an unreachable, possibly invalid state through the weighted critic."""
    if not weighted:
        return critic(states)
    shape = prefix_weights.shape
    flat = states.reshape(-1, states.shape[-1])
    supported = prefix_weights.reshape(-1) > 0
    values = torch.zeros(flat.shape[0], dtype=states.dtype, device=states.device)
    if bool(supported.any()):
        values[supported] = critic(flat[supported])
    return values.reshape(shape)


def critic_update(critic, optimizer, inputs, target_values, prefix_weights, batch, variant):
    """One optimizer step, or no step at all for a zero-support minibatch.

    The same full permutation is drawn in all arms. Filtering happens *within*
    that batch, so weighting does not change subsequent random draws.
    """
    weighted = uses_support_weights(variant)
    if weighted:
        batch = batch[prefix_weights[batch] > 0]
        if not len(batch):
            return None
    prediction = critic(inputs[batch])
    loss = critic_loss(prediction, target_values[batch], prefix_weights[batch], variant)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite critic loss; no optimizer step was taken.")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()


def train_variant(config, output, world, data, variant="conditional_weighted", seed=0,
                  n=1024, horizon=16, iterations=18000, device="cuda", threads=8,
                  checkpoint_iterations=DEFAULT_GRID, resume=False, log_every=100, windows_cache=None,
                  resume_every=250):
    """Train one arm. Training count, model, data, optimizers and RNG schedule are matched.

    Checkpoint state includes both optimizers and CPU/CUDA RNG state. Resume
    rejects changes to code, episode bytes, checkpoint bytes or experimental
    settings. Time spent saving and a resumed job's setup are reported separately.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant}")
    if config.scenario != "challenge":
        raise ValueError("This controlled study uses challenge with privileged route subgoals.")
    if min(n, horizon, iterations, threads, log_every, resume_every) < 1:
        raise ValueError("Batch, horizon, iterations, threads and logging interval must be positive.")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu for a short integration run.")
    from .dream import StartWindows
    from .model import checkpoint_calibration, load_world_model
    from .policy import CriticMLP, PolicyMLP, save_policy
    from .train import seed_everything

    started = time.perf_counter()
    output, world = Path(output), Path(world)
    data = [Path(p) for p in data]
    gamma, lam, learning_rate = 0.99, 0.95, 3e-4
    grid = sorted({0, iterations, *(int(v) for v in checkpoint_iterations if 0 <= int(v) <= iterations)})
    model_hash = sha256_file(world)
    data_hash, data_rows = data_identity(data)
    code_hash, code_rows = source_identity()
    settings = {
        "variant": variant, "seed": int(seed), "world_sha256": model_hash,
        "data_sha256": data_hash, "source_sha256": code_hash,
        "n": int(n), "horizon": int(horizon), "iterations": int(iterations),
        "actor_lr": learning_rate, "critic_lr": learning_rate, "gamma": gamma, "lam": lam,
        "scenario": config.scenario, "subgoal": True, "env_config": config_dict(config),
        "checkpoint_iterations": grid, "device": str(device), "threads": int(threads),
        "critic_epochs": 5, "critic_minibatches": 4,
        "resume_every": int(resume_every),
    }
    if output.exists():
        if not resume:
            raise FileExistsError(f"{output} exists. Use --resume to continue a matching run.")
        old = json.loads((output / "run.json").read_text())
        for key, value in settings.items():
            if old.get(key) != value:
                raise ValueError(f"Resume mismatch in {key}; the old run is preserved.")
        if old.get("complete"):
            print(f"Already complete: {output}", flush=True)
            return old
    else:
        if resume:
            raise FileNotFoundError(f"No run to resume at {output}")
        output.mkdir(parents=True)
        save_json(output / "data_identity.json", {"sources": [str(p) for p in data], "episodes": data_rows})
        save_json(output / "source_identity.json", code_rows)

    seed_everything(seed)
    torch.set_num_threads(threads)
    model, metadata = load_world_model(world, device)
    calibration = checkpoint_calibration(metadata)[:2]
    mean, std = model.mean, model.std
    if windows_cache is None:
        windows = StartWindows(data, subgoal=True)
    else:
        from .training_cache import load_windows
        windows = load_windows(windows_cache, data, expected_data_hash=data_hash)
        print(f"Loaded prepared CPU training examples from {windows_cache}.", flush=True)
    if not len(windows.starts):
        raise ValueError("The supplied episodes contain no eligible five-step burn-in starts.")
    windows_t = windows.to(device)
    policy, critic = PolicyMLP().to(device), CriticMLP().to(device)
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate, betas=(0.9, 0.95))
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=learning_rate, betas=(0.9, 0.95))
    generator = torch.Generator().manual_seed(seed)
    initial_hash = parameter_identity(policy, critic)
    iteration = 0
    training_seconds = rollout_seconds = update_seconds = checkpoint_seconds = resumed_setup_seconds = 0.0
    actor_loss = critic_loss_value = 0.0
    setup_seconds = time.perf_counter() - started
    runtime = {"python": platform.python_version(), "torch": str(torch.__version__),
               "numpy": np.__version__, "platform": platform.platform(),
               "device": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else platform.processor()}
    run_meta = dict(settings, world=str(world), data=[str(p) for p in data],
                    eligible_starts=int(len(windows.starts)), logged_transitions=int(len(windows.fed)),
                    initial_parameters_sha256=initial_hash, runtime=runtime, complete=False)
    csv_path = output / "rollouts.csv"
    if resume:
        state = torch.load(output / "trainer_state.pt", map_location=device, weights_only=True)
        policy.load_state_dict(state["policy"])
        critic.load_state_dict(state["critic"])
        policy_optimizer.load_state_dict(state["policy_optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        generator.set_state(state["generator_rng"].cpu())
        torch.set_rng_state(state["torch_rng"].cpu())
        if str(device).startswith("cuda"):
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        iteration = int(state["iteration"])
        training_seconds = float(state["training_seconds"])
        rollout_seconds = float(state["rollout_seconds"])
        update_seconds = float(state["update_seconds"])
        checkpoint_seconds = float(state["checkpoint_seconds"])
        resumed_setup_seconds = float(state.get("resumed_setup_seconds", 0)) + setup_seconds
        setup_seconds = float(state["setup_seconds"])
        actor_loss, critic_loss_value = float(state["actor_loss"]), float(state["critic_loss"])
        # Discard only unsaved trailing iterations in this run's log; they will be recomputed.
        with csv_path.open(newline="") as handle:
            saved_rows = [r for r in csv.DictReader(handle) if int(r["iteration"]) <= iteration]
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(saved_rows)
    else:
        with csv_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(LOG_COLUMNS)
    save_json(output / "run.json", run_meta)

    def save_resume_state():
        """Frequent recovery saves do not add scientific checkpoint candidates."""
        nonlocal checkpoint_seconds
        before = time.perf_counter()
        state = {"policy": policy.state_dict(), "critic": critic.state_dict(),
                 "policy_optimizer": policy_optimizer.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                 "generator_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else [],
                 "iteration": iteration, "training_seconds": training_seconds, "setup_seconds": setup_seconds,
                 "resumed_setup_seconds": resumed_setup_seconds, "rollout_seconds": rollout_seconds,
                 "update_seconds": update_seconds, "checkpoint_seconds": checkpoint_seconds,
                 "actor_loss": actor_loss, "critic_loss": critic_loss_value}
        temporary = output / "trainer_state.tmp.pt"
        torch.save(state, temporary)
        temporary.replace(output / "trainer_state.pt")
        progress = output / "resume_position.json"
        temporary_progress = output / "resume_position.json.writing"
        temporary_progress.write_text(json.dumps({"iteration": iteration, "target_iterations": iterations,
                                                  "note": "Recovery state; not an extra checkpoint for model selection."}) + "\n")
        temporary_progress.replace(progress)
        checkpoint_seconds += time.perf_counter() - before

    def save(label):
        nonlocal checkpoint_seconds
        before = time.perf_counter()
        directory = output / label
        directory.mkdir(exist_ok=True)
        saved_meta = {
            "env_config": config_dict(config), "task": "challenge+subgoal",
            "arm": "b-wm-consistency", "variant": variant, "seed": seed,
            "world": str(world), "world_sha256": model_hash, "data_sha256": data_hash,
            "source_sha256": code_hash, "initial_parameters_sha256": initial_hash,
            "wall_seconds": setup_seconds + training_seconds, "training_seconds": training_seconds,
            "setup_seconds": setup_seconds, "resumed_setup_seconds": resumed_setup_seconds,
            "rollout_seconds": rollout_seconds, "update_seconds": update_seconds,
            "checkpoint_seconds": checkpoint_seconds, "sim_transitions": 0,
            "imagined_transitions": iteration * n * horizon, "train_transitions": iteration * n * horizon,
            "bptt": {"n": n, "horizon": horizon, "gamma": gamma, "lam": lam,
                     "learning_rate": learning_rate, "device": device, "threads": threads,
                     "iterations": iteration, "variant": variant},
            "privileged": ["map A* path", "true position"],
            "last_loss": actor_loss, "last_critic_loss": critic_loss_value,
            "runtime": runtime,
        }
        save_policy(directory / "policy.pt", policy, mean, std, 10.0)
        save_json(directory / "training.json", saved_meta)
        checkpoint_seconds += time.perf_counter() - before
        save_resume_state()

    if iteration == 0:
        save("ckpt-i000000")
    for iteration in range(iteration + 1, iterations + 1):
        begin = time.perf_counter()
        draw = torch.randint(len(windows.starts), (n,), generator=generator)
        starts = windows_t["starts"][draw.to(device)]
        out = rollout(policy, critic, model, windows_t, starts, config, calibration, True, horizon, gamma, mean, std)
        actor_objective = -out["objective"].mean()
        actor_loss = float(actor_objective.detach())
        if not math.isfinite(actor_loss):
            raise FloatingPointError(f"Nonfinite actor loss at iteration {iteration}; last checkpoint is preserved.")
        forward_end = time.perf_counter()
        policy_optimizer.zero_grad()
        actor_objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError(f"Nonfinite actor gradient at iteration {iteration}.")
        torch.nn.utils.clip_grad_value_(policy.parameters(), 0.1)
        policy_optimizer.step()
        weighted = uses_support_weights(variant)
        with torch.no_grad():
            values = support_values(critic, out["states"], out["weights"], weighted)
            rewards = out["rewards"]
            if weighted:
                rewards = torch.where(out["weights"][:-1] > 0, rewards, torch.zeros_like(rewards))
            target_tensor = targets(rewards, values, out["weights"], variant, gamma, lam)
            # This diagnostic uses the *same* states/critic for both equations.
            conditional = targets(rewards, values, out["weights"], "conditional", gamma, lam)
            old = targets(rewards, values, out["weights"], "legacy", gamma, lam)
            supported = out["weights"][:-1] > 0
            target_gap = float((conditional - old).abs()[supported].mean())
        inputs = out["states"][:-1].reshape(-1, 44)
        target_flat = target_tensor.reshape(-1).to(inputs.dtype)
        prefix = out["critic_weights"].reshape(-1)
        skipped, critic_losses = 0, []
        for _ in range(5):
            for batch in torch.randperm(len(inputs), device=inputs.device).chunk(4):
                loss = critic_update(critic, critic_optimizer, inputs, target_flat, prefix, batch, variant)
                if loss is None:
                    skipped += 1
                else:
                    critic_losses.append(float(loss))
        critic_loss_value = critic_losses[-1] if critic_losses else 0.0
        mean_prefix = float(prefix.mean())
        effective = float(prefix.sum().square() / prefix.square().sum())
        survival_h = float(out["weights"][-1].mean())
        zero_fraction = float((prefix == 0).to(torch.float32).mean())
        end = time.perf_counter()
        rollout_seconds += forward_end - begin
        update_seconds += end - forward_end
        training_seconds += end - begin
        row = (iteration, iteration * n * horizon, setup_seconds + training_seconds, training_seconds,
               rollout_seconds, update_seconds, actor_loss, critic_loss_value, survival_h,
               zero_fraction, mean_prefix, effective, target_gap, skipped)
        with csv_path.open("a", newline="") as handle:
            csv.writer(handle).writerow(row)
        if iteration == 1 or iteration % log_every == 0 or iteration == iterations:
            print(f"{variant} seed={seed} update={iteration}/{iterations} "
                  f"actor_loss={actor_loss:.5f} critic_loss={critic_loss_value:.5f} "
                  f"train_seconds={training_seconds:.1f}", flush=True)
        if iteration in grid:
            save(f"ckpt-i{iteration:06d}")
        elif iteration % resume_every == 0:
            save_resume_state()
    save("ckpt-final")
    run_meta.update(complete=True, wall_seconds=setup_seconds + training_seconds,
                    training_seconds=training_seconds, setup_seconds=setup_seconds,
                    resumed_setup_seconds=resumed_setup_seconds, checkpoint_seconds=checkpoint_seconds,
                    imagined_transitions=iterations * n * horizon, rollout_seconds=rollout_seconds,
                    update_seconds=update_seconds, final_policy_sha256=sha256_file(output / "ckpt-final/policy.pt"))
    save_json(output / "run.json", run_meta)
    return run_meta


def check_calculation(output):
    """Executable, exactly solvable regression examples; no flight-performance claims."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rewards = torch.tensor([[0.], [0.], [1.]], dtype=torch.float64)
    values = torch.zeros(4, 1, dtype=torch.float64)
    weights = torch.tensor([[1.], [.5], [.25], [.125]], dtype=torch.float64)
    legacy = targets(rewards, values, weights, "legacy", 1., 1.)
    conditional = targets(rewards, values, weights, "conditional", 1., 1.)
    actor = float((weights[:-1] * rewards).sum())
    assert float(legacy[0]) == .125 and float(conditional[0]) == actor == .25
    long_weights = .99 ** torch.arange(17, dtype=torch.float64)[:, None]
    long_values = torch.zeros(17, 1, dtype=torch.float64)
    long_values[-1] = 1.
    zero_rewards = torch.zeros(16, 1, dtype=torch.float64)
    result = {
        "status": "passed", "meaning": "Arithmetic verification, not evidence of better navigation.",
        "three_step_example": {"rewards": [0, 0, 1], "conditional_continuation": [.5, .5, .5],
                               "cumulative_survival": [1, .5, .25, .125], "gamma": 1, "lambda": 1,
                               "actor_expected_reward": actor, "legacy_target": float(legacy[0]),
                               "corrected_target": float(conditional[0])},
        "sixteen_step_example": {"description": "Hypothetical 1% stopping probability per step; unit terminal value.",
                                 "legacy_tail_coefficient": float(targets(zero_rewards, long_values, long_weights, "legacy", 1, 1)[0]),
                                 "correct_tail_coefficient": float(targets(zero_rewards, long_values, long_weights, "conditional", 1, 1)[0])},
        "variants": list(VARIANTS),
    }
    save_json(output / "calculation_check.json", result)
    print(json.dumps(result, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Reproduce the exact 0.125 versus 0.25 error.")
    check.add_argument("--output", default="runs/bptt-consistency/check")
    train = commands.add_parser("train", help="Train one matched experimental arm.")
    train.add_argument("--output", required=True)
    train.add_argument("--world", default=DEFAULT_WORLD)
    train.add_argument("--data", nargs="+", default=DEFAULT_DATA)
    train.add_argument("--variant", choices=VARIANTS, default="conditional_weighted")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--n", type=int, default=1024)
    train.add_argument("--horizon", type=int, default=16)
    train.add_argument("--iterations", type=int, default=18000)
    train.add_argument("--device", default="cuda")
    train.add_argument("--threads", type=int, default=8)
    train.add_argument("--checkpoint-iterations", nargs="+", type=int, default=DEFAULT_GRID)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--log-every", type=int, default=100)
    train.add_argument("--windows-cache", help="Verified training examples prepared during the CPU setup stage")
    train.add_argument("--resume-every", type=int, default=250, help="Save recoverable training state every N updates")
    for name in ("evaluate", "freeze", "confirm", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("--root", default="runs/bptt-consistency/full")
        if name in ("evaluate", "freeze"):
            command.add_argument("--course-start", type=int, default=1430000 if name == "evaluate" else 1440000)
            command.add_argument("--episodes", type=int, default=50 if name == "evaluate" else 150)
            command.add_argument("--max-steps", type=int, default=600)
        if name == "freeze":
            command.add_argument("--expected-seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args(argv)
    if args.command == "check":
        return check_calculation(args.output)
    if args.command == "train":
        return train_variant(EnvConfig(scenario="challenge"), args.output, args.world, args.data,
                             args.variant, args.seed, args.n, args.horizon, args.iterations,
                             args.device, args.threads, args.checkpoint_iterations, args.resume, args.log_every,
                             args.windows_cache, args.resume_every)
    from . import bptt_study_eval
    if args.command == "evaluate":
        result = bptt_study_eval.evaluate_study(args.root, args.course_start, args.episodes, args.max_steps)
    elif args.command == "freeze":
        result = bptt_study_eval.freeze_study(args.root, args.course_start, args.episodes,
                                             tuple(args.expected_seeds), args.max_steps)
    elif args.command == "confirm":
        result = bptt_study_eval.confirm_study(args.root)
    else:
        result = bptt_study_eval.summarize_study(args.root)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
