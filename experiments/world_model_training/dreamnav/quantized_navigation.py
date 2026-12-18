"""Paired CPU navigation pilot for an FP32 world model and its INT8 copy.

Run ``python -m dreamnav.quantized_navigation --help``. This module does not
train models. Both copies fly the same validation courses with the existing
route-subgoal MPC controller. A five-course pilot is not a final quality claim.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

from .config import EnvConfig, MPCConfig, config_dict


ARMS = ("fp32", "int8")
RESERVED_STUDY_RANGES = (
    (1_430_000, 1_430_049, "BPTT development courses"),
    (1_440_000, 1_440_149, "BPTT final evaluation courses"),
)
CSV_FIELDS = (
    "arm", "pair_index", "execution_position", "controller_seed", "controller", "layout_id",
    "success", "collision", "timeout", "waypoints_reached", "path_length_m", "duration_s", "return",
    "latency_mean_ms", "latency_p95_ms", "deadline_miss_fraction", "fallbacks", "fallbacks_no_valid",
    "fallbacks_risk", "fallbacks_non_finite", "training_transitions", "rule_hovers", "vetoed_steps",
    "decisions", "episode_wall_seconds", "trajectory_key",
)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def course_spec(course_start, episodes, max_steps):
    """Use the validation block and preserve the separate BPTT study courses."""
    if (type(course_start) is not int or type(episodes) is not int or type(max_steps) is not int
            or episodes < 1 or max_steps < 1
            or not 1_000_000 <= course_start < course_start + episodes <= 2_000_000):
        raise ValueError("Use positive integer episode/step counts and absolute course IDs inside "
                         "the validation block, 1000000 through 1999999.")
    last = course_start + episodes - 1
    for first_reserved, last_reserved, name in RESERVED_STUDY_RANGES:
        if course_start <= last_reserved and first_reserved <= last:
            raise ValueError(f"Requested course range overlaps {name}: {first_reserved} through {last_reserved}. "
                             "The quantization pilot defaults to 1431000.")
    ledger = Path(__file__).resolve().parents[1] / "data" / "planned-ranges.json"
    if not ledger.is_file():
        raise ValueError(f"Missing course-range ledger: {ledger}")
    for entry in json.loads(ledger.read_text()):
        if ("challenge" in entry["scenarios"] and course_start <= entry["last"]
                and entry["first"] <= last):
            raise ValueError(f"Requested course range overlaps an existing evaluation: {entry['name']}.")
    return {"scenario": "challenge", "split": "val", "course_start": course_start,
            "episodes": episodes, "layout_ids": list(range(course_start, course_start + episodes)),
            "max_steps": max_steps, "controller": "mpc+subgoal", "controller_seed_rule": "absolute course ID",
            "order_rule": "FP32 then INT8 on even pair indices; INT8 then FP32 on odd pair indices"}


def validate_metadata(fp32_metadata, int8_metadata, fp32_sha256):
    """Reject unrelated models or a simultaneous change in collision calibration."""
    if fp32_metadata.get("quantization"):
        raise ValueError("The --fp32 checkpoint is already quantized. Supply the original floating-point world model.")
    quantization = int8_metadata.get("quantization", {})
    if quantization.get("format") != "dreamnav-gru-dynamic-int8-v1":
        raise ValueError("The --int8 checkpoint must be the DreamNav dynamic INT8 world-model export.")
    if quantization.get("source_sha256") != fp32_sha256:
        raise ValueError("The INT8 checkpoint was not exported from this exact FP32 checkpoint: SHA256 differs.")
    for field in ("env_config", "train_transitions", "lead_steps", "model_config"):
        if fp32_metadata.get(field) != int8_metadata.get(field):
            raise ValueError(f"FP32 and INT8 checkpoint metadata differs for {field}.")
    if fp32_metadata.get("architecture", "gru") != int8_metadata.get("architecture", "gru"):
        raise ValueError("FP32 and INT8 checkpoint architectures differ.")
    for field, default in (("collision_a", 1.0), ("collision_b", 0.0), ("risk_threshold", None),
                           ("calibration", None)):
        if fp32_metadata.get(field, default) != int8_metadata.get(field, default):
            raise ValueError(f"FP32 and INT8 collision calibration differs for {field}. "
                             "This comparison must change quantization only.")
    a = float(fp32_metadata.get("collision_a", 1.0))
    b = float(fp32_metadata.get("collision_b", 0.0))
    threshold = fp32_metadata.get("risk_threshold")
    if not math.isfinite(a) or not math.isfinite(b) or (threshold is not None and
                                                       not math.isfinite(float(threshold))):
        raise ValueError("Checkpoint collision calibration contains a non-finite value.")
    return {"collision_a": a, "collision_b": b, "checkpoint_risk_threshold": threshold,
            "effective_risk_threshold": MPCConfig().risk_threshold if threshold is None else float(threshold),
            "calibration": fp32_metadata.get("calibration"), "int8_export": quantization}


def _load_pair(fp32, int8, config, fp32_hash):
    from .model import load_world_model
    fp32_model, fp32_metadata = load_world_model(fp32, device="cpu")
    int8_model, int8_metadata = load_world_model(int8, device="cpu")
    matched = validate_metadata(fp32_metadata, int8_metadata, fp32_hash)
    saved = fp32_metadata.get("env_config", {})
    for key, value in config_dict(config).items():
        if key not in {"scenario", "waypoints", "max_steps"} and saved.get(key) != value:
            raise ValueError(f"Checkpoint/environment mismatch for {key}: {saved.get(key)!r} != {value!r}.")
    # Controllers load their own fresh copy for every flight. No hidden state or
    # planner RNG carries over from a previous course or the other model.
    del fp32_model, int8_model
    return matched


def _run_flight(checkpoint, config, mpc_config, course_id):
    """Use the existing simulator and decision timer without generating plots."""
    from .env import DreamNavEnv
    from .evaluate import run_episode
    from .route_subgoals import RouteSubgoalController
    env = DreamNavEnv(config)
    controller = None
    try:
        controller = RouteSubgoalController("mpc+subgoal", config, checkpoint, mpc_config, seed=course_id)
        tick = time.perf_counter()
        row, trajectory = run_episode(env, controller, course_id)
        row["episode_wall_seconds"] = time.perf_counter() - tick
        row["decisions"] = int(env.steps)
        return row, trajectory
    finally:
        if controller is not None:
            controller.close()
        env.close()


def _mean(values):
    return float(statistics.fmean(values))


def aggregate_pairs(rows, course_ids):
    """Summarize complete pairs, giving each course equal latency weight.

    This intentionally calculates no confidence interval from the default tiny
    pilot. Duplicate, partial and unmatched rows are errors, not reusable data.
    """
    course_ids = list(course_ids)
    if not course_ids or len(set(course_ids)) != len(course_ids):
        raise ValueError("Expected a nonempty list of unique course IDs.")
    pairs = {course: {} for course in course_ids}
    for row in rows:
        course, arm = row["layout_id"], row["arm"]
        if course not in pairs or arm not in ARMS or arm in pairs[course]:
            raise ValueError("Episode rows contain an unexpected course, unknown arm, or duplicate arm/course pair.")
        latency = float(row["latency_mean_ms"])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("Mean decision latency must be finite and positive for every completed flight.")
        pairs[course][arm] = row
    if any(set(pair) != set(ARMS) for pair in pairs.values()):
        raise ValueError("Both FP32 and INT8 must have one completed flight on every requested course.")
    n = len(course_ids)
    summaries = {}
    for arm in ARMS:
        arm_rows = [pairs[course][arm] for course in course_ids]
        summaries[arm] = {
            "episodes": n, "successes": sum(int(row["success"]) for row in arm_rows),
            "collisions": sum(int(row["collision"]) for row in arm_rows),
            "timeouts": sum(int(row["timeout"]) for row in arm_rows),
            "mean_decision_latency_ms": _mean(float(row["latency_mean_ms"]) for row in arm_rows),
            "mean_waypoints_reached": _mean(float(row["waypoints_reached"]) for row in arm_rows),
            "mean_deadline_miss_fraction": _mean(float(row["deadline_miss_fraction"]) for row in arm_rows),
            "total_decisions": sum(int(row["decisions"]) for row in arm_rows),
            "mean_simulated_duration_s": _mean(float(row["duration_s"]) for row in arm_rows),
        }
    paired = []
    for course in course_ids:
        fp, qi = pairs[course]["fp32"], pairs[course]["int8"]
        paired.append({"layout_id": course,
                       "fp32_success": bool(fp["success"]), "int8_success": bool(qi["success"]),
                       "fp32_collision": bool(fp["collision"]), "int8_collision": bool(qi["collision"]),
                       "fp32_timeout": bool(fp["timeout"]), "int8_timeout": bool(qi["timeout"]),
                       "fp32_latency_mean_ms": float(fp["latency_mean_ms"]),
                       "int8_latency_mean_ms": float(qi["latency_mean_ms"]),
                       "latency_change_ms_int8_minus_fp32": float(qi["latency_mean_ms"]) - float(fp["latency_mean_ms"]),
                       "latency_ratio_fp32_over_int8": float(fp["latency_mean_ms"]) / float(qi["latency_mean_ms"]),
                       "fp32_waypoints_reached": int(fp["waypoints_reached"]),
                       "int8_waypoints_reached": int(qi["waypoints_reached"])})
    return {"courses": n, "arms": summaries, "pairs": paired,
            "paired": {
                "success_gained": sum(not p["fp32_success"] and p["int8_success"] for p in paired),
                "success_lost": sum(p["fp32_success"] and not p["int8_success"] for p in paired),
                "collision_added": sum(not p["fp32_collision"] and p["int8_collision"] for p in paired),
                "collision_removed": sum(p["fp32_collision"] and not p["int8_collision"] for p in paired),
                "mean_latency_change_ms_int8_minus_fp32": _mean(p["latency_change_ms_int8_minus_fp32"] for p in paired),
                "ratio_of_course_mean_latencies_fp32_over_int8":
                    summaries["fp32"]["mean_decision_latency_ms"] / summaries["int8"]["mean_decision_latency_ms"],
                "median_course_latency_ratio_fp32_over_int8":
                    float(statistics.median(p["latency_ratio_fp32_over_int8"] for p in paired)),
            },
            "latency_definition": "Time around route context update and controller.act in run_episode; "
                                  "excludes simulator stepping, recurrent-state update after the action, "
                                  "checkpoint loading and environment construction. Each course receives equal weight.",
            "inference_limit": "This is a validation pilot on one pair of checkpoints. "
                               "It does not establish unchanged navigation quality or performance on other CPUs. "
                               "No confidence interval or significance claim is computed."}


def render_report(result, spec):
    fp, qi = result["arms"]["fp32"], result["arms"]["int8"]
    paired, n = result["paired"], result["courses"]
    ratio = paired["ratio_of_course_mean_latencies_fp32_over_int8"]
    reduction = 100 * (1 - qi["mean_decision_latency_ms"] / fp["mean_decision_latency_ms"])
    quality = ("This is a shortened compatibility check because the episode limit was below 600 steps. "
               "Its timeouts do not measure the full mission." if spec["courses"]["max_steps"] < 600 else
               "This is a navigation pilot, not the final demonstration that quantization preserves mission quality.")
    rows = ["# FP32 versus INT8 navigation pilot", "", quality, "",
            f"The two models flew the same {n} challenge courses. FP32 completed {fp['successes']}/{n}; "
            f"INT8 completed {qi['successes']}/{n}. The mean decision latency was "
            f"{fp['mean_decision_latency_ms']:.3f} ms for FP32 and {qi['mean_decision_latency_ms']:.3f} ms for INT8. "
            f"The FP32/INT8 latency ratio was {ratio:.3f}; a value above 1 means INT8 took less time. "
            f"The measured latency reduction was {reduction:.2f}% (a negative value means slower).", "",
            "## What was held constant", "",
            "The simulator, courses, route guidance, planning settings and collision calibration were identical. "
            "The INT8 source hash matches the FP32 checkpoint. Each flight starts with a new controller and "
            "a planner random seed equal to its course ID. Execution order alternates between models on successive courses. "
            "The controller receives the map route and true position, as the existing route-subgoal baseline does.", "",
            "The planner uses a 10-step prediction horizon, 128 candidate action sequences, 16 elites and 4 search iterations. "
            f"Both models run on CPU with one PyTorch compute thread. Each flight is limited to "
            f"{spec['courses']['max_steps']} navigation steps. No training occurs.", "",
            "## Measurements", "",
            "| Measurement | FP32 | INT8 |", "|---|---:|---:|",
            f"| Completed missions | {fp['successes']}/{n} | {qi['successes']}/{n} |",
            f"| Flights ending in collision | {fp['collisions']}/{n} | {qi['collisions']}/{n} |",
            f"| Flights reaching the time limit | {fp['timeouts']}/{n} | {qi['timeouts']}/{n} |",
            f"| Mean waypoints reached, out of 3 | {fp['mean_waypoints_reached']:.3f} | {qi['mean_waypoints_reached']:.3f} |",
            f"| Mean decision latency, ms | {fp['mean_decision_latency_ms']:.3f} | {qi['mean_decision_latency_ms']:.3f} |",
            f"| Mean fraction of decisions over 100 ms | {fp['mean_deadline_miss_fraction']:.3f} | {qi['mean_deadline_miss_fraction']:.3f} |",
            f"| Number of decisions measured | {fp['total_decisions']} | {qi['total_decisions']} |", "",
            f"INT8 gained success on {paired['success_gained']} courses and lost success on {paired['success_lost']} courses. "
            f"It added collisions on {paired['collision_added']} courses and removed collisions on {paired['collision_removed']} courses. "
            f"The mean paired latency change, INT8 minus FP32, was "
            f"{paired['mean_latency_change_ms_int8_minus_fp32']:.3f} ms.", "",
            result["latency_definition"], "",
            "The flights can take different actions after quantization, so the models may visit different states and "
            "make different numbers of decisions. These timings measure the controller during each model's own flights. "
            "Use the separate fixed-input inference benchmark to compare model computation on identical inputs.", "",
            "## Each matched course", "",
            "| Course | FP32 result | INT8 result | FP32 mean ms | INT8 mean ms | FP32/INT8 |",
            "|---|---|---|---:|---:|---:|"]
    for p in result["pairs"]:
        outcome = lambda arm: ", ".join(label for flag, label in (("success", "success"), ("collision", "collision"),
                                                                ("timeout", "time limit")) if p[f"{arm}_{flag}"]) or "other stop"
        rows.append(f"| {p['layout_id']} | {outcome('fp32')} | {outcome('int8')} | "
                    f"{p['fp32_latency_mean_ms']:.3f} | {p['int8_latency_mean_ms']:.3f} | "
                    f"{p['latency_ratio_fp32_over_int8']:.3f} |")
    rows += ["", "## What the result does and does not establish", "", result["inference_limit"], "",
             "The collision probability calibration was kept fixed to isolate the effect of quantization. "
             "Matching the calibration numbers does not guarantee that quantized predictions remain equally calibrated. "
             "A larger comparison on new courses is needed before claiming preserved navigation quality. "
             "The reserved BPTT final courses were not used.", "",
             "## Files", "",
             "- `spec.json` records checkpoint hashes, code hashes, settings, course IDs and runtime before the flights.",
             "- `episodes.csv` contains one row per completed flight and is flushed after every flight.",
             "- `trajectories.npz` contains position sequences; each CSV row names its trajectory key.",
             "- `navigation_results.json` contains complete paired measurements and the definitions used here.", ""]
    return "\n".join(rows)


def compare_navigation(fp32, int8, out, episodes=5, course_start=1_431_000, max_steps=600):
    """Fly a fresh, paired validation pilot and return the saved numerical result."""
    fp32, int8, out = (Path(p).expanduser().resolve() for p in (fp32, int8, out))
    if out.exists():
        raise ValueError(f"Output folder already exists: {out}. Use a new folder; partial results are never reused.")
    for path in (fp32, int8):
        if not path.is_file():
            raise ValueError(f"Checkpoint does not exist: {path}")
    if fp32 == int8:
        raise ValueError("FP32 and INT8 checkpoint paths must be different.")
    courses = course_spec(course_start, episodes, max_steps)
    config = EnvConfig(scenario="challenge", max_steps=max_steps)
    mpc = MPCConfig()
    hashes = {"fp32": _sha(fp32), "int8": _sha(int8)}
    import numpy as np
    import torch
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        matched = _load_pair(fp32, int8, config, hashes["fp32"])
        source_root = Path(__file__).resolve().parent
        source_files = ("quantized_navigation.py", "quantization.py", "model.py", "evaluate.py", "env.py",
                        "route_subgoals.py", "planner.py", "config.py")
        spec = {"schema_version": 1, "experiment": "paired_fp32_int8_navigation_pilot",
                "created_utc": datetime.now(timezone.utc).isoformat(), "courses": courses,
                "env_config": config_dict(config), "mpc_config": config_dict(mpc),
                "checkpoints": {arm: {"path": str(path), "sha256": hashes[arm], "bytes": path.stat().st_size}
                                for arm, path in (("fp32", fp32), ("int8", int8))},
                "matched_checkpoint_metadata": matched,
                "code_sha256": {name: _sha(source_root / name) for name in source_files},
                "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "numpy": str(np.__version__), "platform": platform.platform(),
                            "machine": platform.machine(), "processor": platform.processor(),
                            "logical_cpus": os.cpu_count(), "device": "cpu", "torch_threads": torch.get_num_threads(),
                            "torch_interop_threads": torch.get_num_interop_threads(),
                            "quantized_engine": torch.backends.quantized.engine},
                "privileged_inputs": ["map A* path", "true position"],
                "note": "Pilot only. No significance or preserved-quality claim from five courses. "
                        "Default full-mission limit is 600 steps; shorter runs check compatibility only."}
        out.mkdir(parents=True, exist_ok=False)
        _json(out / "spec.json", spec)
        rows, trajectories = [], {}
        try:
            with (out / "episodes.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
                writer.writeheader()
                stream.flush()
                for index, course in enumerate(courses["layout_ids"]):
                    order = ARMS if index % 2 == 0 else tuple(reversed(ARMS))
                    for position, arm in enumerate(order):
                        print(f"Course {index + 1}/{episodes}, ID {course}: flying {arm.upper()} "
                              f"(up to {max_steps} steps).", flush=True)
                        row, trajectory = _run_flight(fp32 if arm == "fp32" else int8, config, mpc, course)
                        key = f"{arm}_course_{course}"
                        row.update({"arm": arm, "pair_index": index, "execution_position": position,
                                    "controller_seed": course, "trajectory_key": key})
                        if row["layout_id"] != course:
                            raise ValueError("Simulator returned a different course ID than requested.")
                        writer.writerow(row)
                        stream.flush()
                        rows.append(row)
                        trajectories[key] = trajectory
                        print(f"  {arm.upper()}: success={row['success']}, collision={row['collision']}, "
                              f"timeout={row['timeout']}, mean decision={row['latency_mean_ms']:.3f} ms.", flush=True)
            result = aggregate_pairs(rows, courses["layout_ids"])
            if _sha(fp32) != hashes["fp32"] or _sha(int8) != hashes["int8"]:
                raise ValueError("A source checkpoint changed during evaluation. This run is not a valid paired comparison.")
            result.update({"schema_version": 1, "complete": True, "output": str(out), "spec": "spec.json"})
            report = render_report(result, spec)
            with (out / "trajectories.npz").open("xb") as stream:
                np.savez_compressed(stream, **trajectories)
            with (out / "NAVIGATION_REPORT.md").open("x") as stream:
                stream.write(report)
            # Write the completion record last, after all deliverables exist.
            _json(out / "navigation_results.json", result)
            print(f"Paired navigation pilot completed. Read {out / 'NAVIGATION_REPORT.md'}", flush=True)
            return result
        except BaseException as error:
            # Preserve completed raw flights, but never label or reuse them as a
            # complete comparison. A retry must use a new output directory.
            if not (out / "trajectories.npz").exists():
                with (out / "trajectories.npz").open("xb") as stream:
                    np.savez_compressed(stream, **trajectories)
            _json(out / "INCOMPLETE.json", {"complete": False, "completed_flights": len(rows),
                                          "error_type": type(error).__name__, "error": str(error),
                                          "instruction": "Keep these diagnostics and retry into a new output folder."})
            raise
    finally:
        torch.set_num_threads(original_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fp32", required=True, help="Original trained floating-point world checkpoint")
    parser.add_argument("--int8", required=True, help="INT8 copy exported from that exact FP32 checkpoint")
    parser.add_argument("--out", required=True, help="New output folder; existing folders are never changed")
    parser.add_argument("--episodes", type=int, default=5, help="Number of paired courses (default 5: a pilot)")
    parser.add_argument("--course-start", type=int, default=1_431_000, help="First absolute validation course ID")
    parser.add_argument("--max-steps", type=int, default=600, help="Navigation steps per flight (default 600)")
    args = parser.parse_args(argv)
    try:
        compare_navigation(args.fp32, args.int8, args.out, args.episodes, args.course_start, args.max_steps)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Navigation comparison stopped: {error}\n")


if __name__ == "__main__":
    main()
