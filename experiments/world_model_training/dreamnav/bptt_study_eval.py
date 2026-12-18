"""Matched simulator evaluation, immutable selection, and scoring for the BPTT study.

Heavy simulator imports are local to _run_flight. Selection/provenance checks and
paired statistics can therefore be tested without PyBullet or PyTorch.
"""
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .config import EnvConfig

VARIANTS = ("legacy", "conditional", "weighted", "conditional_weighted")
COMMON_FIELDS = ("world_sha256", "data_sha256", "source_sha256", "n", "horizon", "iterations",
                 "actor_lr", "critic_lr", "gamma", "lam", "scenario", "subgoal", "env_config",
                 "device", "threads", "critic_epochs", "critic_minibatches", "runtime")
SELECTION_RULE = "maximum development mean_gp; ties: fewer actor iterations, then checkpoint label"
RAW_FILES = ("episodes.csv", "summary.json", "trajectories.npz", "goal_progress.json")
CHECKPOINT_RE = re.compile(r"ckpt-i([0-9]+)$")


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _course_spec(start, episodes, max_steps):
    if (type(start) is not int or type(episodes) is not int or type(max_steps) is not int
            or episodes < 1 or max_steps < 1 or not 1_000_000 <= start < start + episodes <= 2_000_000):
        raise ValueError("Use positive episode/step counts and absolute course IDs inside the val block.")
    return {"scenario": "challenge", "split": "val", "course_start": start, "episodes": episodes,
            "layout_ids": list(range(start, start + episodes)), "max_steps": max_steps,
            "controller": "policy+subgoal", "controller_seed": 0}


def _check_ledger(spec):
    ledger = Path(__file__).resolve().parents[1] / "data" / "planned-ranges.json"
    if not ledger.is_file():
        raise ValueError(f"Missing course-range ledger: {ledger}")
    first, last = spec["layout_ids"][0], spec["layout_ids"][-1]
    for row in _read(ledger):
        if "challenge" in row["scenarios"] and first <= row["last"] and row["first"] <= last:
            raise ValueError(f"Course range overlaps existing ledger entry: {row['name']}")


def _runs(root):
    rows = []
    for variant in VARIANTS:
        for path in sorted((root / variant).glob("seed*/run.json")):
            run = _read(path)
            seed = run.get("seed")
            if type(seed) is not int or seed < 0 or path.parent.name != f"seed{seed}":
                raise ValueError(f"Invalid seed identity in {path}")
            if run.get("variant") != variant or run.get("complete") is not True:
                raise ValueError(f"Incomplete or incorrectly identified training run: {path}")
            if run.get("scenario") != "challenge" or run.get("subgoal") is not True:
                raise ValueError(f"Study requires challenge+subgoal: {path}")
            rows.append((path.parent, run))
    if not rows:
        raise ValueError(f"No complete BPTT study runs under {root}")
    return rows


def _checkpoints(run_dir, run):
    grid = []
    for path in sorted(run_dir.glob("ckpt-i*")):
        match = CHECKPOINT_RE.fullmatch(path.name)
        if not path.is_dir() or match is None:
            continue
        training = _read(path / "training.json")
        iteration = int(match.group(1))
        if training.get("bptt", {}).get("iterations") != iteration:
            raise ValueError(f"Checkpoint label/update count disagree: {path}")
        if not (path / "policy.pt").is_file():
            raise ValueError(f"Missing policy: {path}")
        grid.append((iteration, path))
    if not grid:
        raise ValueError(f"No iteration checkpoints in {run_dir}")
    declared = run.get("checkpoint_iterations")
    if declared is not None and sorted(declared) != sorted(i for i, _ in grid):
        raise ValueError(f"Missing or unexpected declared checkpoints in {run_dir}")
    if len({i for i, _ in grid}) != len(grid):
        raise ValueError(f"Duplicate iteration checkpoints in {run_dir}")
    final = run_dir / "ckpt-final"
    final_iteration = _read(final / "training.json").get("bptt", {}).get("iterations")
    if final_iteration != run["iterations"] or max(i for i, _ in grid) != final_iteration:
        raise ValueError(f"Final checkpoint does not reach the declared training budget: {run_dir}")
    if not (final / "policy.pt").is_file():
        raise ValueError(f"Missing final policy in {run_dir}")
    last_grid = next(path for i, path in grid if i == final_iteration)
    if _sha(last_grid / "policy.pt") != _sha(final / "policy.pt"):
        raise ValueError(f"Final policy differs from the last fixed-update checkpoint: {run_dir}")
    return [path for _, path in sorted(grid)] + [final]


def _flight_spec(root, run_dir, checkpoint, courses):
    training = _read(checkpoint / "training.json")
    config = dict(training["env_config"])
    config["max_steps"] = courses["max_steps"]
    if config.get("scenario") != "challenge":
        raise ValueError(f"Checkpoint was not trained on challenge courses: {checkpoint}")
    return {"schema_version": 1, "courses": courses, "checkpoint": str(checkpoint.relative_to(root)),
            "policy_sha256": _sha(checkpoint / "policy.pt"),
            "training_sha256": _sha(checkpoint / "training.json"), "run_sha256": _sha(run_dir / "run.json"),
            "env_config": config}


def _boolean(value):
    if value not in ("True", "False"):
        raise ValueError(f"Invalid episode boolean {value!r}")
    return value == "True"


def _metrics(directory, spec):
    with (directory / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = spec["courses"]["layout_ids"]
    ids = [int(row["layout_id"]) for row in rows]
    if len(set(ids)) != len(ids) or sorted(ids) != expected:
        raise ValueError(f"Flight course IDs differ from the declared matched list: {directory}")
    if any(row["controller"] != "policy+subgoal" for row in rows):
        raise ValueError(f"Unexpected controller in {directory}")
    gp_file = _read(directory / "goal_progress.json")
    if set(gp_file) != {"policy+subgoal"}:
        raise ValueError(f"Unexpected goal-progress controllers: {directory}")
    g = gp_file["policy+subgoal"]
    if (len(g["layout_ids"]) != len(set(g["layout_ids"])) or sorted(g["layout_ids"]) != expected
            or len(g["gp"]) != len(expected)):
        raise ValueError(f"Goal-progress course list differs: {directory}")
    gp = dict(zip(g["layout_ids"], g["gp"]))
    courses = []
    for row in sorted(rows, key=lambda item: int(item["layout_id"])):
        lid = int(row["layout_id"])
        item = {"layout_id": lid, "success": _boolean(row["success"]), "collision": _boolean(row["collision"]),
                "timeout": _boolean(row["timeout"]), "gp": float(gp[lid])}
        for key in ("return", "path_length_m", "duration_s", "latency_mean_ms", "latency_p95_ms",
                    "deadline_miss_fraction", "waypoints_reached"):
            if key in row:
                item[key] = float(row[key])
        if not all(math.isfinite(value) for value in item.values()):
            raise ValueError(f"Nonfinite evaluation outcome: {directory}, course {lid}")
        if not -1e-6 <= item["gp"] <= 1 + 1e-6:
            raise ValueError(f"Goal progress outside [0,1]: {directory}, course {lid}")
        if item["success"] and (item["collision"] or item["timeout"]):
            raise ValueError(f"Contradictory success outcome: {directory}, course {lid}")
        courses.append(item)
    def mean(key):
        return float(np.mean([item[key] for item in courses]))
    result = {"complete": True, "spec": spec, "episodes": len(courses), "mean_gp": mean("gp"),
              "success_rate": mean("success"), "collision_rate": mean("collision"),
              "timeout_rate": mean("timeout"), "courses": courses,
              "raw_sha256": {name: _sha(directory / name) for name in RAW_FILES}}
    if "return" in courses[0]:
        result["mean_return"] = mean("return")
    return result


def _verified_metrics(directory, spec):
    saved = _read(directory / "metrics.json")
    if (saved.get("spec") != spec or saved.get("complete") is not True
            or _read(directory / "spec.json") != spec):
        raise ValueError(f"Evaluation configuration or checkpoint changed: {directory}")
    current = _metrics(directory, spec)
    if saved != current:
        raise ValueError(f"Evaluation results changed after completion: {directory}")
    return saved


def _run_flight(checkpoint, directory, spec):
    from .evaluate import evaluate
    from .goal_progress import flight_gp

    with (directory / "flight.log").open("w") as stream, redirect_stdout(stream), redirect_stderr(stream):
        evaluate(EnvConfig(**spec["env_config"]), directory, ["policy+subgoal"],
                 policy=checkpoint / "policy.pt", split="val", seed=0,
                 layout_offset=spec["courses"]["course_start"] - 1_000_000,
                 episodes=spec["courses"]["episodes"])
        flight_gp(directory)


def _evaluate_one(root, run_dir, checkpoint, courses, directory):
    spec = _flight_spec(root, run_dir, checkpoint, courses)
    if (directory / "metrics.json").is_file():
        return _verified_metrics(directory, spec)
    if directory.exists():
        if not (directory / "spec.json").is_file() or _read(directory / "spec.json") != spec:
            raise ValueError(f"Existing incomplete flight has incompatible provenance: {directory}")
        # Preserve incomplete output before replaying exactly the same frozen flight.
        index = 1
        while directory.with_name(f"{directory.name}.incomplete-{index}").exists():
            index += 1
        directory.rename(directory.with_name(f"{directory.name}.incomplete-{index}"))
    directory.mkdir(parents=True)
    _write(directory / "spec.json", spec)
    _run_flight(checkpoint, directory, spec)
    result = _metrics(directory, spec)
    _write(directory / "metrics.json", result)
    return result


def evaluate_study(root, course_start=1_430_000, episodes=50, max_steps=600):
    """Evaluate every saved checkpoint on one locked development course list."""
    root = Path(root).resolve()
    if (root / "frozen_study.json").exists():
        raise ValueError("Study is frozen; development selection cannot be extended.")
    spec = _course_spec(course_start, episodes, max_steps)
    _check_ledger(spec)
    spec_path = root / "development_spec.json"
    if spec_path.exists() and _read(spec_path) != spec:
        raise ValueError("Development course/configuration specification is already locked.")
    runs = _runs(root)
    _write(spec_path, spec)
    table = []
    for run_dir, run in runs:
        for checkpoint in _checkpoints(run_dir, run):
            out = root / "evaluation" / "development" / run_dir.relative_to(root) / checkpoint.name
            metric = _evaluate_one(root, run_dir, checkpoint, spec, out)
            table.append({"variant": run["variant"], "seed": run["seed"], "checkpoint": checkpoint.name,
                          "mean_gp": metric["mean_gp"], "success_rate": metric["success_rate"]})
    result = {"spec": spec, "checkpoints": table}
    _write(root / "development_results.json", result)
    return result


def select_checkpoint(points):
    """Select solely on development goal progress, never on final-course outcomes."""
    if not points:
        raise ValueError("Cannot select from an empty checkpoint list.")
    for point in points:
        if not math.isfinite(point["mean_gp"]):
            raise ValueError("Checkpoint selection requires finite development goal progress.")
    return min(points, key=lambda p: (-p["mean_gp"], p["iterations"], p["checkpoint"]))


def _development_records(root, runs, courses):
    records, points = [], {}
    for run_dir, run in runs:
        name = str(run_dir.relative_to(root))
        points[name] = []
        for checkpoint in _checkpoints(run_dir, run):
            out = root / "evaluation" / "development" / name / checkpoint.name
            spec = _flight_spec(root, run_dir, checkpoint, courses)
            metric = _verified_metrics(out, spec)
            training = _read(checkpoint / "training.json")
            record = {"checkpoint": str(checkpoint.relative_to(root)),
                      "policy_sha256": spec["policy_sha256"], "training_sha256": spec["training_sha256"],
                      "evaluation": str(out.relative_to(root)), "metrics_sha256": _sha(out / "metrics.json"),
                      "iterations": training["bptt"]["iterations"], "mean_gp": metric["mean_gp"]}
            records.append(record)
            points[name].append(record)
    return records, points


def freeze_study(root, course_start=1_440_000, episodes=150, expected_seeds=(0, 1, 2), max_steps=600):
    """Freeze complete matched runs, development-only selections and final course IDs."""
    root = Path(root).resolve()
    final = _course_spec(course_start, episodes, max_steps)
    frozen_path = root / "frozen_study.json"
    if frozen_path.exists():
        frozen = _verify_frozen(root)
        if frozen["final_spec"] != final or frozen["expected_seeds"] != list(expected_seeds):
            raise ValueError("A frozen study cannot change its final courses, seeds or evaluation settings.")
        return frozen
    _check_ledger(final)
    dev = _read(root / "development_spec.json")
    if set(final["layout_ids"]) & set(dev["layout_ids"]):
        raise ValueError("Development and final course lists overlap.")
    if final["max_steps"] != dev["max_steps"]:
        raise ValueError("Development and confirmation must share the same episode limit.")
    if len(set(expected_seeds)) != len(expected_seeds) or not expected_seeds:
        raise ValueError("Expected training seeds must be a nonempty distinct list.")
    runs = _runs(root)
    observed = {(run["variant"], run["seed"]) for _, run in runs}
    required = {(variant, seed) for variant in VARIANTS for seed in expected_seeds}
    if observed != required:
        raise ValueError(f"Need complete four-arm seed matrix; missing={sorted(required-observed)}, extra={sorted(observed-required)}")
    reference = {key: runs[0][1][key] for key in COMMON_FIELDS}
    grid_reference = None
    run_hashes = {}
    initial_by_seed = {}
    for run_dir, run in runs:
        if not all(run["runtime"].get(key) for key in ("python", "torch", "numpy")):
            raise ValueError(f"Missing Python/PyTorch/NumPy runtime identity: {run_dir}")
        if {key: run[key] for key in COMMON_FIELDS} != reference:
            raise ValueError(f"Training runs are not comparable: {run_dir}")
        initial = run.get("initial_parameters_sha256")
        if not initial:
            raise ValueError(f"Missing initial actor/critic parameter identity: {run_dir}")
        if run["seed"] in initial_by_seed and initial_by_seed[run["seed"]] != initial:
            raise ValueError(f"Same-seed initial parameters differ across variants: seed {run['seed']}")
        initial_by_seed[run["seed"]] = initial
        if "checkpoint_iterations" not in run:
            raise ValueError(f"run.json must declare checkpoint_iterations before freezing: {run_dir}")
        grid = [path.name for path in _checkpoints(run_dir, run)]
        if grid_reference is not None and grid != grid_reference:
            raise ValueError("Checkpoint update grids differ between arms/seeds.")
        grid_reference = grid
        run_hashes[str(run_dir.relative_to(root))] = _sha(run_dir / "run.json")
    records, by_run = _development_records(root, runs, dev)
    selections = {}
    for name, points in by_run.items():
        # ckpt-final aliases the last iteration: use the actual iteration label in selection.
        selected = select_checkpoint([p for p in points if not p["checkpoint"].endswith("/ckpt-final")])
        final_point = next(p for p in points if p["checkpoint"].endswith("/ckpt-final"))
        selections[name] = {"selected": selected, "final": final_point}
    frozen = {"schema_version": 1, "selection_rule": SELECTION_RULE,
              "expected_seeds": list(expected_seeds), "shared_config": reference,
              "development_spec": dev, "development_spec_sha256": _sha(root / "development_spec.json"),
              "development_records": records, "development_sha256": _digest(records),
              "run_sha256": run_hashes, "selections": selections, "final_spec": final,
              "course_range_note": "Checked against uploaded ledger; live-team use is not independently known."}
    _write(frozen_path, frozen)
    return frozen


def _verify_frozen(root):
    frozen = _read(root / "frozen_study.json")
    if _sha(root / "development_spec.json") != frozen["development_spec_sha256"]:
        raise ValueError("Development specification changed after freezing.")
    runs = _runs(root)
    current_names = {str(path.relative_to(root)) for path, _ in runs}
    if current_names != set(frozen["run_sha256"]):
        raise ValueError("Training-run set changed after freezing.")
    for name, expected in frozen["run_sha256"].items():
        if _sha(root / name / "run.json") != expected:
            raise ValueError(f"Training-run metadata changed after freezing: {name}")
    records, by_run = _development_records(root, runs, frozen["development_spec"])
    if records != frozen["development_records"] or _digest(records) != frozen["development_sha256"]:
        raise ValueError("Development evidence/checkpoint hashes changed after freezing.")
    if set(frozen["selections"]) != set(by_run):
        raise ValueError("Frozen selections do not cover the complete training-run matrix.")
    for name, kinds in frozen["selections"].items():
        expected_selected = select_checkpoint([p for p in by_run[name]
                                               if not p["checkpoint"].endswith("/ckpt-final")])
        expected_final = next(p for p in by_run[name] if p["checkpoint"].endswith("/ckpt-final"))
        if kinds != {"selected": expected_selected, "final": expected_final}:
            raise ValueError(f"Frozen selection is inconsistent with development evidence: {name}")
        for kind, point in kinds.items():
            checkpoint = root / point["checkpoint"]
            if (_sha(checkpoint / "policy.pt") != point["policy_sha256"]
                    or _sha(checkpoint / "training.json") != point["training_sha256"]):
                raise ValueError(f"Frozen {kind} checkpoint changed: {name}")
    return frozen


def confirm_study(root):
    """Fly only frozen selected/final policies; exact completed flights are resumed."""
    root = Path(root).resolve()
    frozen = _verify_frozen(root)
    locked = {"frozen_sha256": _sha(root / "frozen_study.json"), "spec": frozen["final_spec"]}
    lock_path = root / "confirmation_spec.json"
    if lock_path.exists() and _read(lock_path) != locked:
        raise ValueError("Confirmation already started with a different frozen specification.")
    _write(lock_path, locked)
    results = {}
    for name, kinds in frozen["selections"].items():
        results[name] = {}
        completed_by_hash = {}
        for kind in ("final", "selected"):
            point = kinds[kind]
            checkpoint = root / point["checkpoint"]
            if point["policy_sha256"] in completed_by_hash:
                results[name][kind] = dict(completed_by_hash[point["policy_sha256"]], alias_of="final")
                continue
            out = root / "evaluation" / "confirmation" / name / kind
            metric = _evaluate_one(root, root / name, checkpoint, frozen["final_spec"], out)
            entry = {"evaluation": str(out.relative_to(root)), "checkpoint": point["checkpoint"],
                     "policy_sha256": point["policy_sha256"], "success_rate": metric["success_rate"],
                     "collision_rate": metric["collision_rate"], "mean_gp": metric["mean_gp"]}
            results[name][kind] = entry
            completed_by_hash[point["policy_sha256"]] = entry
    result = {"complete": True, **locked, "runs": results}
    _write(root / "confirmation_results.json", result)
    return result


def paired_course_stats(a, b, bootstrap_samples=10_000, seed=0):
    """Difference a-b, paired by course; resample courses, not seed/course rows."""
    if not a or set(a) != set(b):
        raise ValueError("Paired statistics require identical nonempty course IDs.")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    differences = np.asarray([a[key] - b[key] for key in sorted(a)], dtype=np.float64)
    if not np.isfinite(differences).all():
        raise ValueError("Nonfinite paired outcomes.")
    rng = np.random.default_rng(seed)
    means = differences[rng.integers(len(differences), size=(bootstrap_samples, len(differences)))].mean(axis=1)
    return {"n_courses": len(differences), "difference": float(differences.mean()),
            "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
            "wins": int(np.sum(differences > 0)), "losses": int(np.sum(differences < 0)),
            "ties": int(np.sum(differences == 0)), "bootstrap_samples": bootstrap_samples,
            "uncertainty": "Course bootstrap after averaging training seeds; not uncertainty over all possible training seeds."}


def _course_means(metrics, key):
    sets = [{row["layout_id"] for row in metric["courses"]} for metric in metrics]
    if not sets or not sets[0] or any(ids != sets[0] for ids in sets):
        raise ValueError("Training seeds do not share one exact course list.")
    values = [{row["layout_id"]: float(row[key]) for row in metric["courses"]} for metric in metrics]
    return {lid: float(np.mean([value[lid] for value in values])) for lid in sorted(sets[0])}


def _csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_curves(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharey="row")
    colors = {"legacy": "#6b7280", "conditional": "#2563eb", "weighted": "#d97706",
              "conditional_weighted": "#15803d"}
    for variant in VARIANTS:
        group = [row for row in rows if row["variant"] == variant and row["checkpoint"] != "ckpt-final"]
        if not group:
            continue
        for row_index, metric in enumerate(("mean_gp", "success_rate", "collision_rate")):
            for col, x in enumerate(("iterations", "wall_seconds")):
                ax = axes[row_index, col]
                for training_seed in sorted({row["seed"] for row in group}):
                    points = sorted((row for row in group if row["seed"] == training_seed), key=lambda p: p[x])
                    ax.plot([p[x] for p in points], [p[metric] for p in points], color=colors[variant], alpha=0.2)
                averages = []
                for iteration in sorted({row["iterations"] for row in group}):
                    points = [row for row in group if row["iterations"] == iteration]
                    averages.append((float(np.mean([p[x] for p in points])), float(np.mean([p[metric] for p in points]))))
                ax.plot(*zip(*averages), color=colors[variant], label=variant)
    for row_index, label in enumerate(("Mean goal progress", "Mission success rate", "Collision rate")):
        axes[row_index, 0].set_ylabel(label)
        for ax in axes[row_index]:
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.2)
    axes[2, 0].set_xlabel("Actor updates")
    axes[2, 1].set_xlabel("Elapsed seconds including setup, excluding checkpoint saves")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Development courses: faint lines are individual seeds; bold lines are means")
    fig.tight_layout()
    target = root / "development_curves.png"
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return target.name


def summarize_study(root):
    """Write measured development curves and, when present, frozen confirmation contrasts."""
    root = Path(root).resolve()
    runs = _runs(root)
    dev = _read(root / "development_spec.json")
    curve_rows = []
    for run_dir, run in runs:
        for checkpoint in _checkpoints(run_dir, run):
            out = root / "evaluation" / "development" / run_dir.relative_to(root) / checkpoint.name
            metric = _verified_metrics(out, _flight_spec(root, run_dir, checkpoint, dev))
            training = _read(checkpoint / "training.json")
            curve_rows.append({"variant": run["variant"], "seed": run["seed"], "checkpoint": checkpoint.name,
                               "iterations": training["bptt"]["iterations"], "wall_seconds": training["wall_seconds"],
                               "setup_seconds": training["setup_seconds"], "imagined_transitions": training["train_transitions"],
                               "mean_gp": metric["mean_gp"], "success_rate": metric["success_rate"],
                               "collision_rate": metric["collision_rate"], "timeout_rate": metric["timeout_rate"],
                               "mean_return": metric.get("mean_return"),
                               "policy_sha256": metric["spec"]["policy_sha256"]})
    _csv(root / "development_curves.csv", curve_rows)
    result = {"schema_version": 1, "development": curve_rows, "final_confirmation_complete": False,
              "training_runs": [{"variant": run["variant"], "seed": run["seed"], "iterations": run["iterations"],
                                 "n": run["n"], "horizon": run["horizon"]} for _, run in runs],
              "note": "Development outcomes select checkpoints; only frozen confirmation estimates their held-out performance."}
    if (root / "frozen_study.json").exists():
        frozen = _verify_frozen(root)
        result["frozen_sha256"] = _sha(root / "frozen_study.json")
        result["expected_seeds"] = frozen["expected_seeds"]
        result["final_course_count"] = frozen["final_spec"]["episodes"]
        result["selections"] = frozen["selections"]
        if (root / "confirmation_results.json").exists():
            confirmed = _read(root / "confirmation_results.json")
            if not confirmed.get("complete") or confirmed["frozen_sha256"] != result["frozen_sha256"]:
                raise ValueError("Confirmation output does not match the frozen study.")
            table, arms, contrasts = [], {}, {}
            for kind in ("final", "selected"):
                arms[kind] = {}
                means = {}
                for variant in VARIANTS:
                    members = []
                    for seed in frozen["expected_seeds"]:
                        name = f"{variant}/seed{seed}"
                        entry = confirmed["runs"][name][kind]
                        checkpoint = root / entry["checkpoint"]
                        metric = _verified_metrics(root / entry["evaluation"],
                                                   _flight_spec(root, root / name, checkpoint, frozen["final_spec"]))
                        members.append(metric)
                        table.append({"variant": variant, "seed": seed, "kind": kind,
                                      "checkpoint": frozen["selections"][name][kind]["checkpoint"],
                                      "success_rate": metric["success_rate"], "collision_rate": metric["collision_rate"],
                                      "timeout_rate": metric["timeout_rate"], "mean_gp": metric["mean_gp"],
                                      "episodes": metric["episodes"], "mean_return": metric.get("mean_return")})
                    means[variant] = _course_means(members, "success")
                    arms[kind][variant] = {key: {"mean": float(np.mean([m[key] for m in members])),
                                                        "seed_min": min(m[key] for m in members),
                                                        "seed_max": max(m[key] for m in members)}
                                                 for key in ("success_rate", "collision_rate", "timeout_rate", "mean_gp")}
                contrasts[kind] = {f"{variant}-minus-legacy": paired_course_stats(means[variant], means["legacy"])
                                   for variant in VARIANTS[1:]}
                interaction = {lid: means["conditional_weighted"][lid] - means["conditional"][lid]
                               - means["weighted"][lid] + means["legacy"][lid] for lid in means["legacy"]}
                contrasts[kind]["interaction"] = paired_course_stats(interaction, {lid: 0.0 for lid in interaction})
            result.update(final_confirmation_complete=True, confirmation=table, arms=arms, paired_success=contrasts)
            _csv(root / "confirmation_table.csv", table)
    result["development_plot"] = _plot_curves(root, curve_rows)
    _write(root / "results.json", result)
    from .study_report import write_study_report
    write_study_report(root)
    return result
