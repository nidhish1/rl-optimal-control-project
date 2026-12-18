"""Quantize the corrected movement policies after the training study is evaluated.

The fixed target is the conditional training variant. Its checkpoint for each
training seed is chosen by the already frozen development-course rule. Final
test outcomes never choose the variant, training seed, or checkpoint here.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch
from torch import nn

from .config import EnvConfig, config_dict
from .policy import PolicyMLP, load_policy
from .quantization import choose_engine


FORMAT = "dreamnav-policy-dynamic-int8-v1"
VARIANT = "conditional"
QLinear = torch.ao.nn.quantized.dynamic.Linear


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def quantize_policy(policy, engine=None):
    """Copy and convert the three Linear layers; retain floating-point Tanh."""
    if type(policy) is not PolicyMLP:
        raise ValueError("This converter requires the DreamNav PolicyMLP movement policy.")
    if any(p.device.type != "cpu" for p in policy.parameters()):
        raise ValueError("Policy quantization runs on CPU. Move the source policy to CPU first.")
    selected_engine = choose_engine(engine)
    result = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(policy).eval(), {nn.Linear}, dtype=torch.qint8, inplace=True)
    result.quantization_engine = selected_engine
    return result.eval()


def save_quantized_policy(path, policy, mean, std, clip, source):
    layers = {name: {"weight": module.weight(), "bias": module.bias(), "version": module.version}
              for name, module in policy.named_modules() if isinstance(module, QLinear)}
    if set(layers) != {"net.0", "net.2", "net.4"}:
        raise ValueError("The movement policy must have all three Linear layers converted to INT8.")
    path = Path(path)
    if path.exists():
        raise ValueError(f"Refusing to replace a checkpoint: {path}")
    payload = {"policy_quantization_format": FORMAT, "engine": policy.quantization_engine,
               "torch_version": str(torch.__version__), "layers": layers,
               "mean": torch.as_tensor(mean).detach().float().cpu().clone(),
               "std": torch.as_tensor(std).detach().float().cpu().clone(), "clip": float(clip),
               "source_checkpoint": str(source), "source_sha256": sha256(source)}
    torch.save(payload, path)
    return payload


def load_quantized_policy(path, device="cpu", *, payload=None):
    """Safely reconstruct INT8 Linear layers from tensors and plain metadata."""
    if torch.device(device).type != "cpu":
        raise ValueError("The INT8 movement policy runs on CPU. Load it with device='cpu'.")
    if payload is None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("policy_quantization_format") != FORMAT:
        raise ValueError("Unknown quantized movement-policy format.")
    policy = quantize_policy(PolicyMLP(), payload["engine"])
    if set(payload["layers"]) != {"net.0", "net.2", "net.4"}:
        raise ValueError("Quantized policy layer names do not match the movement-policy architecture.")
    for name, saved in payload["layers"].items():
        layer = policy.get_submodule(name)
        layer.version = saved["version"]
        layer.set_weight_bias(saved["weight"], saved["bias"])
    mean, std = (torch.as_tensor(payload[key], dtype=torch.float32) for key in ("mean", "std"))
    clip = float(payload["clip"])
    if (mean.shape != (44,) or std.shape != (44,) or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or not (std > 0).all() or not np.isfinite(clip) or clip <= 0):
        raise ValueError("Invalid movement-policy normalization in the INT8 checkpoint.")
    return policy.eval(), mean, std, clip


def study_selection(study, integration_test=False):
    """Verify completed training/evaluation, then read the fixed dev selections."""
    from .bptt_study_eval import _verify_frozen, _verified_metrics, _flight_spec
    study = Path(study).resolve()
    required = ["frozen_study.json", "confirmation_results.json", "results.json"]
    missing = [name for name in required if not (study / name).is_file()]
    if missing:
        raise ValueError("Finish training, development selection, confirmation flights, and summarize before "
                         f"quantization. Missing in {study}: {', '.join(missing)}")
    frozen = _verify_frozen(study)
    frozen_hash = sha256(study / "frozen_study.json")
    confirmation, summary = _read(study / "confirmation_results.json"), _read(study / "results.json")
    if (confirmation.get("complete") is not True or summary.get("final_confirmation_complete") is not True
            or confirmation.get("frozen_sha256") != frozen_hash or summary.get("frozen_sha256") != frozen_hash):
        raise ValueError("The completed evaluation report must match the frozen training study before quantization.")
    seeds = frozen["expected_seeds"]
    smoke = (study / "SMOKE_ONLY.json").is_file()
    if not integration_test and (smoke or seeds != [0, 1, 2]
                                 or frozen["shared_config"].get("iterations") != 18000):
        raise ValueError("The default quantization stage requires the completed 18,000-update study with seeds "
                         "0, 1, and 2. A short plumbing test must explicitly use --integration-test.")
    if integration_test and not smoke:
        raise ValueError("--integration-test requires a study explicitly marked SMOKE_ONLY.json.")
    # Verify the already completed confirmation evidence, but do not use its
    # outcomes to select any policy. Selection remains fixed to development.
    for name, kinds in frozen["selections"].items():
        for kind in ("selected", "final"):
            entry = confirmation["runs"][name][kind]
            source = study / entry["checkpoint"]
            expected_hash = kinds[kind]["policy_sha256"]
            if sha256(source / "policy.pt") != expected_hash:
                raise ValueError(f"Confirmation policy differs from its frozen selection: {name}/{kind}")
            _verified_metrics(study / entry["evaluation"],
                              _flight_spec(study, study / name, source, frozen["final_spec"]))
    selections = []
    for seed in seeds:
        name = f"{VARIANT}/seed{seed}"
        point = frozen["selections"][name]["selected"]
        source = (study / point["checkpoint"] / "policy.pt").resolve()
        if not source.is_relative_to(study):
            raise ValueError("A selected checkpoint escapes the study folder.")
        selections.append({"seed": seed, "variant": VARIANT, "checkpoint": str(source),
                           "policy_sha256": point["policy_sha256"], "selected_update": point["iterations"],
                           "development_mean_goal_progress": point["mean_gp"]})
    return frozen, selections


def course_spec(start, episodes, frozen):
    if type(start) is not int or type(episodes) is not int or episodes < 1 or not (
            1_000_000 <= start < start + episodes <= 2_000_000):
        raise ValueError("Use a positive course count and absolute IDs inside the validation block.")
    ids = set(range(start, start + episodes))
    used = set(frozen["development_spec"]["layout_ids"]) | set(frozen["final_spec"]["layout_ids"])
    # Protect both the planned full study and the older five-course GRU pilot.
    used.update(range(1_430_000, 1_430_050))
    used.update(range(1_440_000, 1_440_150))
    used.update(range(1_431_000, 1_431_005))
    if ids & used:
        raise ValueError("Policy quantization courses overlap training-study or previous quantization courses.")
    ledger = Path(__file__).resolve().parents[1] / "data/planned-ranges.json"
    for item in _read(ledger):
        if "challenge" in item["scenarios"] and start <= item["last"] and item["first"] < start + episodes:
            raise ValueError(f"Policy quantization courses overlap the ledger: {item['name']}")
    return {"start": start, "count": episodes, "layout_ids": sorted(ids), "scenario": "challenge",
            "max_steps": 600, "controller": "policy+subgoal", "split": "val"}


def export_pair(source, destination):
    """Export one verified source without modifying its bytes or normalization."""
    source, destination = Path(source), Path(destination)
    source_hash = sha256(source)
    training = source.parent / "training.json"
    if not training.is_file():
        raise ValueError(f"Missing training metadata beside the policy: {training}")
    if destination.exists():
        raise ValueError(f"Policy export folder already exists: {destination}")
    if "policy_quantization_format" in torch.load(source, map_location="cpu", weights_only=True):
        raise ValueError("The selected source is already quantized. Use its original trained floating-point policy.")
    fp32, mean, std, clip = load_policy(source, "cpu")
    int8 = quantize_policy(fp32)
    for arm in ("fp32", "int8"):
        (destination / arm).mkdir(parents=True, exist_ok=False)
        shutil.copyfile(training, destination / arm / "training.json")
    fp_path, qi_path = destination / "fp32/policy.pt", destination / "int8/policy.pt"
    shutil.copyfile(source, fp_path)
    save_quantized_policy(qi_path, int8, mean, std, clip, source)
    reloaded, qi_mean, qi_std, qi_clip = load_policy(qi_path, "cpu")
    if not torch.equal(mean, qi_mean) or not torch.equal(std, qi_std) or clip != qi_clip:
        raise ValueError("Normalization changed during quantization.")
    probes = torch.randn(128, 44, generator=torch.Generator().manual_seed(90210))
    with torch.inference_mode():
        if not torch.equal(int8(probes), reloaded(probes)):
            raise ValueError("Saved INT8 policy does not exactly reproduce its converted outputs after reload.")
    if sha256(source) != source_hash:
        raise ValueError("Source policy changed during export.")
    return {"fp32": fp_path, "int8": qi_path}, {
        "source_sha256": source_hash, "fp32_bytes": fp_path.stat().st_size,
        "int8_bytes": qi_path.stat().st_size,
        "size_reduction_percent": 100 * (1 - qi_path.stat().st_size / fp_path.stat().st_size),
        "safe_reload_exact": True, "normalization_unchanged": True,
        "int8_sha256": sha256(qi_path)}


@torch.inference_mode()
def benchmark_pair(paths, repeats=200):
    if repeats < 1:
        raise ValueError("Benchmark repeats must be positive.")
    policies = {arm: load_policy(path, "cpu")[0] for arm, path in paths.items()}
    generator = torch.Generator().manual_seed(30210)
    result = []
    for batch in (1, 128):
        # These are synthetic fixed normalized inputs, not evidence of correct
        # actions. Complete paired flights are the navigation-quality test.
        x = torch.randn(batch, 44, generator=generator).clamp(-3, 3)
        for policy in policies.values():
            for _ in range(25):
                policy(x)
        samples = {arm: [] for arm in policies}
        for iteration in range(repeats):
            order = ("fp32", "int8") if iteration % 2 == 0 else ("int8", "fp32")
            for arm in order:
                tick = time.perf_counter_ns()
                policies[arm](x)
                samples[arm].append((time.perf_counter_ns() - tick) / 1e6)
        drift = (policies["fp32"](x) - policies["int8"](x)).abs()
        row = {"batch": batch, "repeats": repeats, "warmup_calls_per_model": 25,
               "input": "fixed synthetic normalized observations; action changes are not task accuracy",
               "action_absolute_change_mean": float(drift.mean()), "action_absolute_change_max": float(drift.max())}
        for arm in samples:
            row[f"{arm}_median_ms"] = float(np.median(samples[arm]))
            row[f"{arm}_p95_ms"] = float(np.quantile(samples[arm], .95))
        row["fp32_over_int8_time_ratio"] = row["fp32_median_ms"] / row["int8_median_ms"]
        result.append(row)
    return result


def _flight(checkpoint, config, course):
    from .env import DreamNavEnv
    from .evaluate import run_episode
    from .route_subgoals import SubgoalPolicyController
    env = DreamNavEnv(config)
    controller = None
    try:
        controller = SubgoalPolicyController("policy+subgoal", config, checkpoint, seed=course)
        row, trajectory = run_episode(env, controller, course)
        row["decisions"] = int(env.steps)
        return row, trajectory
    finally:
        if controller is not None:
            controller.close()
        env.close()


def aggregate(rows, seeds, courses):
    from .bptt_study_eval import paired_course_stats
    expected = {(seed, course, arm) for seed in seeds for course in courses for arm in ("fp32", "int8")}
    records = {}
    for row in rows:
        key = (row["seed"], row["layout_id"], row["precision"])
        if key in records or key not in expected:
            raise ValueError("Duplicate or unexpected policy/precision/course result.")
        if not np.isfinite(row["latency_mean_ms"]) or row["latency_mean_ms"] <= 0:
            raise ValueError("Every completed flight must have a finite positive decision time.")
        records[key] = row
    if set(records) != expected:
        raise ValueError("The policy comparison is incomplete: both precisions must fly every seed/course pair.")
    summaries, per_seed = {}, []
    for arm in ("fp32", "int8"):
        selected = [r for (seed, course, precision), r in records.items() if precision == arm]
        summaries[arm] = {"flights": len(selected),
                          "successes": sum(int(r["success"]) for r in selected),
                          "collisions": sum(int(r["collision"]) for r in selected),
                          "timeouts": sum(int(r["timeout"]) for r in selected),
                          "mean_decision_ms": float(np.mean([r["latency_mean_ms"] for r in selected])),
                          "mean_waypoints": float(np.mean([r["waypoints_reached"] for r in selected]))}
        for seed in seeds:
            subset = [records[seed, course, arm] for course in courses]
            per_seed.append({"seed": seed, "precision": arm, "flights": len(subset),
                             "successes": sum(int(r["success"]) for r in subset),
                             "collisions": sum(int(r["collision"]) for r in subset),
                             "timeouts": sum(int(r["timeout"]) for r in subset)})
    metrics = {}
    for metric in ("success", "collision", "timeout"):
        means = {arm: {course: float(np.mean([float(records[seed, course, arm][metric]) for seed in seeds]))
                       for course in courses} for arm in ("fp32", "int8")}
        metrics[metric] = paired_course_stats(means["int8"], means["fp32"])
    return {"arms": summaries, "per_seed": per_seed, "paired_int8_minus_fp32": metrics,
            "course_count": len(courses), "training_seeds": seeds,
            "latency_definition": "Mean of each seed/course flight's mean controller decision time; "
                                  "includes route-target update and action choice, excludes physics stepping. "
                                  "Equal weight per seed/course. Models may visit different states after rounding."}


def report(spec, result):
    integration = spec["integration_test"]
    rows = ["# Quantization of the trained corrected movement policies", "",
            ("**INTEGRATION TEST ONLY. These short-trained policies do not establish navigation quality.**"
             if integration else "This stage runs after the completed training and flight-evaluation study."), "",
            "## Which network was quantized?", "",
            "The movement policy reads the drone observation and directly chooses four movement commands. "
            "It is the network produced by the corrected training experiment. The prediction network and critic "
            "were not quantized in this stage. The selected floating-point policy was retained beside its INT8 copy.", "",
            "The target training variant was fixed in advance as `conditional`, the future-reward calculation "
            "correction. One policy for every training seed was selected using the study's already frozen "
            "development-course rule. No final-course score chose a variant, seed, or saved checkpoint.", "",
            "## What happened in order?", "",
            "1. Verified completed training, frozen development selection, and the completed confirmation records.",
            "2. Copied each selected floating-point policy and converted its Linear layers to CPU INT8.",
            "3. Saved and reloaded every INT8 file and verified its outputs and observation normalization.",
            "4. Timed fixed model inputs, then flew each policy in both precisions on the same new courses.",
            "5. Wrote the measured results below and retained the original checkpoints.", "",
            "## Which saved policies were used?", "",
            "| Training seed | Selected training update | Source policy |", "|---:|---:|---|"]
    for s in spec["selections"]:
        rows.append(f"| {s['seed']} | {s['selected_update']} | `{s['checkpoint']}` |")
    initial_seeds = [str(s["seed"]) for s in spec["selections"] if s["selected_update"] == 0]
    if initial_seeds:
        rows += ["", "The development rule selected the zero-update, initially untrained policy for seed(s) "
                 + ", ".join(initial_seeds) + ". That choice is retained honestly; it is not evidence of successful corrected training."]
    rows += ["", "## Storage and fixed-input timing", "",
             "| Seed | FP32 file bytes | INT8 file bytes | Size reduction |", "|---:|---:|---:|---:|"]
    for s in result["exports"]:
        rows.append(f"| {s['seed']} | {s['fp32_bytes']:,} | {s['int8_bytes']:,} | {s['size_reduction_percent']:.2f}% |")
    rows += ["", "| Seed | Input batch | FP32 median ms | INT8 median ms |", "|---:|---:|---:|---:|"]
    for entry in result["benchmarks"]:
        for timing in entry["timings"]:
            rows.append(f"| {entry['seed']} | {timing['batch']} | {timing['fp32_median_ms']:.5f} | {timing['int8_median_ms']:.5f} |")
    rows += ["", "Timing uses fixed synthetic normalized inputs, 25 warmups, and alternating precision order. "
             "Batch one matches a single policy decision. Batch 128 is an additional measurement, not the "
             "deployment setting. Action differences on these inputs do not measure navigation accuracy.", "",
             "## Complete simulated flights", "",
             f"Each of {len(spec['selections'])} trained policies flew {spec['courses']['count']} courses in each precision. "
             "Every flight used the same map-assisted controller and a limit of 600 decisions. "
             "Both precisions received the same route guidance and true position. "
             "Their actions and trajectories can differ because of rounding.", "",
             "| Precision | Successful flights | Collisions | Timeouts | Mean decision ms |",
             "|---|---:|---:|---:|---:|"]
    for arm in ("fp32", "int8"):
        a = result["navigation"]["arms"][arm]
        rows.append(f"| {arm.upper()} | {a['successes']}/{a['flights']} | {a['collisions']}/{a['flights']} | "
                    f"{a['timeouts']}/{a['flights']} | {a['mean_decision_ms']:.4f} |")
    if result["navigation"]["arms"]["fp32"]["successes"] == 0:
        rows += ["", "The selected floating-point policies completed no course in this comparison. "
                 "Compressing them does not establish that a useful navigation policy has been obtained."]
    stats = result["navigation"]["paired_int8_minus_fp32"]["success"]
    rows += ["", result["navigation"]["latency_definition"], "",
             f"The measured success-rate difference, INT8 minus FP32, was {100*stats['difference']:+.2f} "
             f"percentage points. Its 95% course-resampling interval was "
             f"[{100*stats['ci95'][0]:+.2f}, {100*stats['ci95'][1]:+.2f}] percentage points. "
             "Training seeds are averaged within courses before resampling. This does not account for every "
             "possible training seed, and a zero-width interval from uniformly failed flights is not evidence "
             "that the models are equivalent.", "",
             "## What these measurements support", "",
             ("This run checks export, loading, measurement, and flight-report generation only. "
              "It cannot establish useful navigation or a quantization benefit." if integration else
              "The tables establish the measured storage, timing, and navigation outcomes for these policies, "
              "courses, and CPU. Smaller files alone do not establish faster decisions or unchanged navigation. "
              "No acceptance threshold for navigation loss was declared, so the report does not automatically "
              "label the quantized policies acceptable or claim general equivalence."), "",
             "## Files", "",
             "- `spec.json`: fixed study identity, selected checkpoints, courses, settings, and runtime.",
             "- `policies/seedN/fp32/policy.pt`: unmodified floating-point policy copy.",
             "- `policies/seedN/int8/policy.pt`: converted CPU movement policy; load with the normal policy loader.",
             "- `episodes.csv`: one record per seed, precision, and course.",
             "- `trajectories.npz`: actual simulated paths, linked by the CSV trajectory key.",
             "- `results.json`: exports, timings, paired outcomes, and runtime measurements.", ""]
    return "\n".join(rows)


def run(study, output, episodes=50, course_start=1_450_000, integration_test=False, repeats=200):
    study, output = Path(study).resolve(), Path(output).resolve()
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Benchmark repeats must be a positive integer.")
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Use a new output folder; prior results are preserved.")
    frozen, selections = study_selection(study, integration_test)
    courses = course_spec(course_start, episodes, frozen)
    config = EnvConfig(**frozen["shared_config"]["env_config"])
    if config.max_steps != 600 or config.scenario != "challenge":
        raise ValueError("Policy quantization requires full 600-step challenge flights.")
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    rows, trajectories, exports, benchmarks, policies = [], {}, [], [], {}
    spec = {"schema_version": 1, "stage": "quantize_corrected_movement_policy_after_training_evaluation",
            "integration_test": bool(integration_test), "study": str(study),
            "frozen_study_sha256": sha256(study / "frozen_study.json"),
            "variant": VARIANT, "selection_rule": frozen["selection_rule"], "selections": selections,
            "courses": courses, "env_config": config_dict(config),
            "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "numpy": str(np.__version__), "machine": platform.machine(), "platform": platform.platform(),
                        "torch_threads": 1, "device": "cpu"},
            "privileged_inputs": ["map A* path", "true position"],
            "source_sha256": {name: sha256(Path(__file__).parent / name) for name in
                              ("policy_quantization.py", "policy.py", "evaluate.py", "route_subgoals.py", "env.py")}}
    _write(output / "spec.json", spec)
    try:
        for selected in selections:
            seed = selected["seed"]
            print(f"Exporting selected corrected policy for training seed {seed}.", flush=True)
            paths, measured = export_pair(selected["checkpoint"], output / "policies" / f"seed{seed}")
            policies[seed] = paths
            exports.append({"seed": seed, **measured})
            benchmarks.append({"seed": seed, "timings": benchmark_pair(paths, repeats)})
        with (output / "episodes.csv").open("x", newline="") as stream:
            writer = None
            for selected in selections:
                seed = selected["seed"]
                for index, course in enumerate(courses["layout_ids"]):
                    order = ("fp32", "int8") if (seed + index) % 2 == 0 else ("int8", "fp32")
                    for precision in order:
                        print(f"Seed {seed}: course {index+1}/{episodes}, ID {course}, {precision.upper()}.", flush=True)
                        row, trajectory = _flight(policies[seed][precision], config, course)
                        key = f"seed{seed}_{precision}_course{course}"
                        row.update(seed=seed, precision=precision, trajectory_key=key)
                        if row["layout_id"] != course:
                            raise ValueError("Simulator returned an unexpected course ID.")
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                        rows.append(row)
                        trajectories[key] = trajectory
                        print(f"  success={row['success']}; collision={row['collision']}; timeout={row['timeout']}", flush=True)
        navigation = aggregate(rows, [s["seed"] for s in selections], courses["layout_ids"])
        if any(sha256(s["checkpoint"]) != s["policy_sha256"] for s in selections):
            raise ValueError("A selected source policy changed during the experiment.")
        if sha256(study / "frozen_study.json") != spec["frozen_study_sha256"]:
            raise ValueError("The frozen checkpoint choices changed during quantization.")
        for exported in exports:
            paths = policies[exported["seed"]]
            if (sha256(paths["fp32"]) != exported["source_sha256"]
                    or sha256(paths["int8"]) != exported["int8_sha256"]):
                raise ValueError("An exported policy changed during flight evaluation.")
        result = {"schema_version": 1, "complete": True, "integration_test": bool(integration_test),
                  "exports": exports, "benchmarks": benchmarks, "navigation": navigation}
        np.savez_compressed(output / "trajectories.npz", **trajectories)
        (output / "REPORT.md").write_text(report(spec, result))
        _write(output / "results.json", result)
        print(f"Policy quantization comparison finished. Read {output / 'REPORT.md'}", flush=True)
        return result
    except BaseException as exc:
        np.savez_compressed(output / "trajectories.npz", **trajectories)
        _write(output / "INCOMPLETE.json", {"complete": False, "completed_flights": len(rows),
                                          "error": str(exc), "error_type": type(exc).__name__})
        raise
    finally:
        torch.set_num_threads(original_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--course-start", type=int, default=1_450_000)
    parser.add_argument("--integration-test", action="store_true",
                        help="Exercise an explicitly marked short study; results cannot establish quality.")
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args(argv)
    try:
        return run(args.study, args.output, args.episodes, args.course_start, args.integration_test, args.repeats)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Policy quantization stopped: {exc}\n")


if __name__ == "__main__":
    main()
