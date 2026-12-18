"""Strict result validation usable by a stdlib-only Slurm coordinator.

Runtime INT8 tensor execution is proved by the producing worker and its saved
conversion trace. This verifier checks its committed files, identities and
complete matched-course matrix without importing a large torch runtime.
"""
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from .protocol import ARMS, DEFAULTS, PROTOCOL, VARIANT


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def inside(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def checked_file(root, relative, expected, full=True):
    name = PurePosixPath(relative)
    if not name.parts or name.is_absolute() or ".." in name.parts or "\\" in relative:
        raise ValueError("Unsafe result artifact path: " + relative)
    path = root.joinpath(*name.parts)
    if path.is_symlink() or not path.is_file() or not inside(path, root):
        raise ValueError("Missing or unsafe result artifact: " + relative)
    if not isinstance(expected, dict) or path.stat().st_size != expected.get("bytes"):
        raise ValueError("Artifact size differs from its completion record: " + relative)
    if full and sha(path) != expected.get("sha256"):
        raise ValueError("Artifact checksum differs from its completion record: " + relative)
    return path


def _validate_row(row):
    for key in ("return", "gp", "path_length_m", "duration_s", "latency_mean_ms", "latency_p95_ms", "deadline_miss_fraction"):
        if not math.isfinite(float(row[key])):
            raise ValueError("Nonfinite evaluation value: " + key)
    if not 0 <= float(row["gp"]) <= 1.000001 or int(row["decisions"]) < 1:
        raise ValueError("Invalid episode goal progress or decision count.")
    if any(type(row[key]) is not bool for key in ("success", "collision", "timeout")):
        raise ValueError("Episode outcomes must be booleans.")
    if row["success"] and (row["collision"] or row["timeout"]):
        raise ValueError("Contradictory success/collision/timeout.")


def validate_complete(output, project=None, full=True, allow_integration=False):
    output = Path(output).resolve()
    result, spec = read(output / "results.json"), read(output / "spec.json")
    spec_hash = sha(output / "spec.json")
    integration = spec.get("integration_test")
    if type(integration) is not bool or (integration and not allow_integration):
        raise ValueError("Synthetic or smoke evidence cannot complete the production experiment.")
    seeds, courses = spec.get("training_seeds", []), spec.get("course_ids", [])
    if (not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds)
            or not courses or any(type(c) is not int for c in courses) or len(set(courses)) != len(courses)):
        raise ValueError("Training seeds and course IDs must be distinct integers.")
    settings = spec.get("settings", {})
    if not integration and (seeds != [0, 1, 2] or courses != list(range(1460000, 1460050)) or settings != DEFAULTS):
        raise ValueError("The full study must use its exact frozen seeds, 50 course IDs and PTQ/QAT budget.")
    expected_count = len(seeds) * len(courses) * 3
    if (spec.get("protocol") != PROTOCOL or spec.get("variant") != VARIANT
            or spec.get("arms") != list(ARMS) or result.get("arms") != list(ARMS)
            or result.get("complete") is not True or result.get("variant") != VARIANT
            or result.get("spec_sha256") != spec_hash or result.get("integration_test") != integration
            or result.get("training_seeds") != seeds or result.get("course_count") != len(courses)
            or result.get("expected_evaluations") != expected_count or result.get("completed_evaluations") != expected_count):
        raise ValueError("The quantization completion record is inconsistent with its protocol.")
    if project is not None:
        project = Path(project).resolve()
        study = Path(spec["study"]).resolve()
        if Path(spec["project"]).resolve() != project or not inside(study, project):
            raise ValueError("Results belong to another project or an external study.")
        if not integration and study != project / "runs/bptt-consistency/full":
            raise ValueError("Full quantization was not based on the original production training study.")
        if sha(study / "frozen_study.json") != spec["frozen_study_sha256"]:
            raise ValueError("Frozen checkpoint selection changed after quantization.")
    artifacts = result.get("artifacts", {})
    required = {"REPORT.md", "episodes.csv", "per_seed.csv", "spec.json", "training_inputs.npz",
                "training_inputs.json", "training_input_indices.csv"}
    for seed in seeds:
        required.update({"policies/seed{}/model_info.json".format(seed), "benchmarks/seed{}.json".format(seed),
                         "benchmarks/seed{}.csv".format(seed), "policies/seed{}/qat_work/qat_state.pt".format(seed),
                         "policies/seed{}/qat_work/qat_training.csv".format(seed)})
        for arm in ARMS:
            required.update({"policies/seed{}/{}/{}".format(seed, arm, name) for name in ("policy.pt", "training.json")})
        for course in courses:
            required.update({"flights/seed{}_course{}.{}".format(seed, course, suffix) for suffix in ("json", "npz")})
    if not isinstance(artifacts, dict) or not required.issubset(artifacts):
        raise ValueError("Completion manifest is missing required source/model/QAT/flight evidence.")
    for name, record in artifacts.items():
        checked_file(output, name, record, full)
    with (output / "episodes.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    expected_keys = {(seed, course, arm) for seed in seeds for course in courses for arm in ARMS}
    indexed = {(int(row["seed"]), int(row["layout_id"]), row["arm"]): row for row in table}
    if len(table) != expected_count or len(indexed) != expected_count or set(indexed) != expected_keys:
        raise ValueError("Episode table does not contain each seed/course/arm exactly once.")
    selections = spec.get("selections", [])
    selected = {row["seed"]: row for row in selections}
    if len(selections) != len(seeds) or set(selected) != set(seeds):
        raise ValueError("Selected original policies do not cover exactly the planned training seeds.")
    for seed in seeds:
        selection = selected[seed]
        info = read(output / "policies" / ("seed" + str(seed)) / "model_info.json")
        if (selection.get("variant") != VARIANT or info.get("source_sha256") != selection.get("policy_sha256")
                or info.get("spec_sha256") != spec_hash or info.get("seed") != seed
                or info.get("selected_update") != selection.get("selected_update")):
            raise ValueError("Exported model identity differs from the frozen source policy.")
        if project is not None:
            source = Path(selection["checkpoint"])
            if not inside(source, Path(spec["study"])) or sha(source) != selection["policy_sha256"]:
                raise ValueError("A selected original policy changed after conversion.")
        if info.get("static_ptq_cost", {}).get("optimizer_updates") != 0:
            raise ValueError("Static PTQ must not include optimizer training.")
        if info.get("qat_cost", {}).get("updates") != settings["qat_updates"]:
            raise ValueError("QAT fine-tuning did not complete its fixed update budget.")
        hashes = {}
        for arm in ARMS:
            rel = "policies/seed{}/{}/policy.pt".format(seed, arm)
            if info["artifacts"][arm] != artifacts[rel]:
                raise ValueError("Model-specific and global artifact identities differ.")
            hashes[arm] = artifacts[rel]["sha256"]
            if arm == "fp32":
                if hashes[arm] != selection["policy_sha256"]:
                    raise ValueError("The FP32 baseline is not the unchanged selected actor.")
                continue
            proof = info.get("validation", {}).get(arm, {})
            trace = proof.get("execution_trace", [])
            if (proof.get("static_linear_layers") != 3 or proof.get("safe_reload_exact") is not True
                    or proof.get("normalization_unchanged") is not True or len(trace) != 3
                    or any(p.get("weight_dtype") != "torch.qint8" or p.get("input_dtype") != "torch.quint8"
                           or p.get("output_dtype") != "torch.quint8" or ".dynamic." in p.get("type", "") for p in trace)):
                raise ValueError("Saved proof does not demonstrate three converted static INT8 layers.")
        with (output / "policies" / ("seed" + str(seed)) / "qat_work/qat_training.csv").open(newline="") as stream:
            trace = list(csv.DictReader(stream))
        if len(trace) != settings["qat_updates"] or [int(x["update"]) for x in trace] != list(range(1, settings["qat_updates"] + 1)):
            raise ValueError("QAT trace is incomplete or contains repeated updates.")
        for row in trace:
            if not all(math.isfinite(float(row[key])) for key in ("action_mse", "gradient_norm_before_clip")):
                raise ValueError("QAT trace contains nonfinite optimization values.")
        for course in courses:
            triplet = read(output / "flights" / ("seed{}_course{}.json".format(seed, course)))
            raw_relative = "flights/seed{}_course{}.npz".format(seed, course)
            rows = triplet.get("rows", [])
            if (triplet.get("complete") is not True or triplet.get("spec_sha256") != spec_hash
                    or triplet.get("seed") != seed or triplet.get("course") != course
                    or triplet.get("model_sha256") != hashes or triplet.get("raw_data") != artifacts[raw_relative]
                    or len(rows) != 3 or {row.get("arm") for row in rows} != set(ARMS)):
                raise ValueError("Committed flight triplet identity is inconsistent.")
            for row in rows:
                if row["seed"] != seed or row["layout_id"] != course:
                    raise ValueError("Committed flight has the wrong seed/course.")
                _validate_row(row)
                csv_row = indexed[(seed, course, row["arm"])]
                if any(str(value) != csv_row.get(key) for key, value in row.items()):
                    raise ValueError("Episode CSV no longer matches its committed flight triplet.")
    return result
