#!/usr/bin/env python3
"""One ordered DreamNav workflow, including submission before a venv exists.

Run through the project-root run.sh. Only Python's standard library is imported
until a worker is inside the installed project environment. The source file's
location determines every project path; the caller's working folder is ignored.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("legacy", "conditional", "weighted", "conditional_weighted")
SEEDS = (0, 1, 2)
FULL = Path("runs/bptt-consistency/full")
QUANT = Path("runs/policy-quantization/full")
WORLD = Path("runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt")
DATA = (Path("data/flights-challenge/train"), Path("data/mpc-train-challenge/train"))
EXPECTED_EPISODES = (1326, 1021)
CACHE = Path("workflow/cache/start_windows.pt")
GPU_PARTITION = "c12m85-a100-1"
CPU_PARTITION = "n2c48m24"
ACCOUNT = "rob_gy_6323-2026fa"
STAGES = ("setup", "gpu-check", "train", "evaluate", "quantize")
RESOURCES = {
    "setup": (CPU_PARTITION, 4, "12G", "02:00:00", False),
    "gpu-check": (GPU_PARTITION, 4, "16G", "00:30:00", True),
    "train": (GPU_PARTITION, 8, "48G", "16:00:00", True),
    "evaluate": (CPU_PARTITION, 4, "12G", "16:00:00", False),
    "quantize": (CPU_PARTITION, 4, "12G", "04:00:00", False),
}
DESCRIPTIONS = {
    "setup": "Create the project environment, verify bundled flight data, prepare the training cache, and check CPU execution.",
    "gpu-check": "Check an allocated GPU with ten short corrected-policy training updates. This is an installation check.",
    "train": "Train all four policy-training versions from three matched starting conditions, for 18000 updates each.",
    "evaluate": "Evaluate saved policies, freeze development-only choices, run separate final courses, and write REPORT.md.",
    "quantize": "Quantize the selected corrected movement policies and compare their original and INT8 versions on CPU.",
}


class WorkflowError(Exception):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing-" + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def state_path(stage):
    return ROOT / "workflow/stages" / (stage + ".json")


def command_text(*arguments):
    return "bash " + shlex.quote(str(ROOT / "run.sh")) + " " + " ".join(shlex.quote(str(a)) for a in arguments)


def run(command):
    print("Running: " + " ".join(shlex.quote(str(a)) for a in command), flush=True)
    return subprocess.run([str(a) for a in command], cwd=str(ROOT), check=True,
                          env=dict(os.environ, PYTHONUNBUFFERED="1"))


def project_python():
    path = ROOT / ".venv/bin/python"
    if not path.is_file():
        raise WorkflowError("The project environment has not been created. Run: " + command_text("submit-setup"))
    return path


def require_stage(stage):
    state = read_json(state_path(stage), {})
    if state.get("status") != "complete":
        raise WorkflowError("Stage '" + stage + "' has not finished successfully. Run " +
                            command_text("status") + " to read its status. Its submission command is: " +
                            command_text("submit-" + stage))


def require_environment():
    record = read_json(ROOT / "workflow/environment.json", {})
    if record.get("status") != "ready":
        raise WorkflowError("No completed environment record exists. First run: " + command_text("submit-setup"))
    if record.get("project_root") != str(ROOT):
        raise WorkflowError("This installed environment belongs to a different project location. "
                            "Do not move an installed project. Run setup again in this folder.")
    project_python()
    return record


def bundled_data_ready():
    return all(sum(1 for _ in (ROOT / rel).glob("episode-*.npz")) == expected
               for rel, expected in zip(DATA, EXPECTED_EPISODES))


def quantization_complete():
    result = read_json(ROOT / QUANT / "results.json", {})
    spec = read_json(ROOT / QUANT / "spec.json", {})
    navigation = result.get("navigation", {})
    frozen = ROOT / FULL / "frozen_study.json"
    return bool(result.get("complete") and result.get("integration_test") is False
                and navigation.get("training_seeds") == list(SEEDS) and navigation.get("course_count") == 50
                and spec.get("variant") == "conditional" and spec.get("integration_test") is False
                and spec.get("courses", {}).get("layout_ids") == list(range(1450000, 1450050))
                and frozen.is_file()
                and spec.get("frozen_study_sha256") == hashlib.sha256(frozen.read_bytes()).hexdigest()
                and (ROOT / QUANT / "REPORT.md").is_file())


def training_progress():
    result = []
    for seed in SEEDS:
        for variant in VARIANTS:
            directory = ROOT / FULL / variant / ("seed" + str(seed))
            metadata_error = None
            try:
                record = read_json(directory / "run.json", {})
            except json.JSONDecodeError as error:
                # A killed writer can leave an incomplete run.json. Keep the
                # run eligible for preserve_unresumable_run in the next job.
                record = {}
                metadata_error = str(error)
            final = directory / "ckpt-final/policy.pt"
            complete = bool(record.get("complete") and record.get("iterations") == 18000 and final.is_file())
            result.append({"variant": variant, "seed": seed, "complete": complete,
                           "started": bool(record) or metadata_error is not None, "directory": str(directory),
                           "metadata_error": metadata_error,
                           "last_update": 18000 if complete else last_logged_update(directory / "rollouts.csv"),
                           "last_saved_update": 18000 if complete else
                               (0 if metadata_error is not None else
                                read_json(directory / "resume_position.json", {}).get("iteration", 0))})
    return result


def last_logged_update(path):
    """Read only the tail of a live training log, not the entire growing file."""
    path = Path(path)
    if not path.is_file():
        return 0
    with path.open("rb") as stream:
        stream.seek(0, 2)
        end = stream.tell()
        stream.seek(max(0, end - 65536))
        lines = stream.read().decode("utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        try:
            row = next(csv.reader([line]))
            # A full diagnostic row has 14 columns. Ignore a partially written
            # trailing row or a truncated first line in the bounded tail.
            if len(row) >= 14 and int(row[0]) >= 0:
                return int(row[0])
        except (ValueError, IndexError, StopIteration, csv.Error):
            continue
    return 0


def require_training():
    missing = [r["variant"] + "/seed" + str(r["seed"]) for r in training_progress() if not r["complete"]]
    if missing:
        raise WorkflowError("Full training is incomplete: " + ", ".join(missing) +
                            ". Check the training log before continuing. Use: " + command_text("logs", "train"))


def evaluation_complete():
    result = read_json(ROOT / FULL / "results.json", {})
    return bool(result.get("final_confirmation_complete") and result.get("expected_seeds") == list(SEEDS)
                and (ROOT / FULL / "frozen_study.json").is_file()
                and (ROOT / FULL / "REPORT.md").is_file())


def require_evaluation():
    require_training()
    if not evaluation_complete():
        raise WorkflowError("The full policy evaluation, frozen checkpoint selection and REPORT.md are not complete. Run: " +
                            command_text("submit-evaluate"))


def preflight(stage):
    if stage == "setup":
        if bundled_data_ready():
            return
        archive = read_json(ROOT / "workflow/upload.json", {}).get("dataset_archive")
        if not archive or not Path(archive).is_file():
            raise WorkflowError("The bundled training data is incomplete: expected 1326 episodes in "
                                "data/flights-challenge/train and 1021 in data/mpc-train-challenge/train. "
                                "Re-extract the complete DreamNav_Run.zip. An optional older TAR can instead be supplied "
                                "with submit-setup --dataset followed by its full path.")
        return
    require_stage("setup")
    environment = require_environment()
    if stage in ("gpu-check", "train") and environment.get("profile") != "gpu":
        raise WorkflowError("This environment was prepared with a CPU-only PyTorch build. "
                            "Run submit-setup to prepare the GPU-capable environment before requesting a GPU job.")
    if stage in ("gpu-check", "train") and not (ROOT / CACHE).is_file():
        raise WorkflowError("The CPU-prepared training cache is missing. Run submit-setup before allocating a GPU.")
    if stage == "gpu-check":
        return
    require_stage("gpu-check")
    if stage in ("evaluate", "quantize"):
        require_training()
    if stage == "quantize":
        require_evaluation()


def job_script(stage):
    partition, cpus, memory, duration, gpu = RESOURCES[stage]
    lines = ["#!/usr/bin/env bash", "# " + DESCRIPTIONS[stage],
             "#SBATCH --job-name=dreamnav-" + stage,
             "#SBATCH --account=" + ACCOUNT, "#SBATCH --partition=" + partition,
             "#SBATCH --cpus-per-task=" + str(cpus), "#SBATCH --mem=" + memory,
             "#SBATCH --time=" + duration]
    if gpu:
        lines.append("#SBATCH --gres=gpu:1")
    lines += ["set -euo pipefail", "export PYTHONUNBUFFERED=1",
              "cd -- " + shlex.quote(str(ROOT)),
              "exec " + command_text("_run", stage), ""]
    return "\n".join(lines)


def latest_job(stage=None):
    jobs = read_json(ROOT / "workflow/jobs.json", [])
    matching = [j for j in jobs if stage is None or j["stage"] == stage]
    return matching[-1] if matching else None


def reject_active_job(stage):
    previous = latest_job(stage)
    if not previous:
        return
    if shutil.which("squeue"):
        response = subprocess.run(["squeue", "--noheader", "--jobs", previous["job_id"], "--format=%T"],
                                  capture_output=True, text=True)
        if response.returncode == 0 and response.stdout.strip():
            raise WorkflowError("Job " + previous["job_id"] + " for " + stage + " is already " +
                                response.stdout.strip() + ". Do not submit it twice. Use: " + command_text("status"))
        if (response.returncode != 0 and "invalid job id" not in response.stderr.lower()
                and read_json(state_path(stage), {}).get("status") == "running"):
            raise WorkflowError("Cannot verify whether the previous " + stage + " job is still running. "
                                "The scheduler returned: " + response.stderr.strip())
    elif read_json(state_path(stage), {}).get("status") == "running":
        raise WorkflowError("A " + stage + " job is recorded as running, and squeue is unavailable in this terminal.")


def submit(stage, dataset=None):
    if not shutil.which("sbatch"):
        raise WorkflowError("The sbatch command is unavailable. Submit from a terminal inside an NYU Cloud Bursting "
                            "CPU Jupyter session at https://ood.burst.hpc.nyu.edu/. This command does not run on a laptop.")
    if dataset is not None:
        if stage != "setup":
            raise WorkflowError("--dataset is only used with submit-setup.")
        archive = Path(dataset).expanduser().resolve()
        if not archive.is_file():
            raise WorkflowError("Dataset TAR does not exist: " + str(archive))
        saved = read_json(ROOT / "workflow/upload.json", {})
        saved["dataset_archive"] = str(archive)
        write_json(ROOT / "workflow/upload.json", saved)
    preflight(stage)
    reject_active_job(stage)
    if stage == "train" and all(row["complete"] for row in training_progress()):
        print("All 12 training runs are already complete. Next: " + command_text("submit-evaluate"))
        return None
    if stage == "evaluate" and evaluation_complete():
        print("Evaluation is already complete. Read " + str(ROOT / FULL / "REPORT.md"))
        print("Next: " + command_text("submit-quantize"))
        return None
    if stage == "quantize" and quantization_complete():
        print("Quantization has a saved report. Read " + str(ROOT / QUANT / "REPORT.md"))
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + str(os.getpid())
    script = ROOT / "workflow/jobs" / (stage + "-" + stamp + ".slurm")
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(job_script(stage))
    logs = ROOT / "workflow/logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_pattern = logs / (stage + "-%j.log")
    command = ["sbatch", "--parsable", "--chdir", str(ROOT), "--output", str(log_pattern), str(script)]
    response = subprocess.run(command, capture_output=True, text=True, cwd=str(ROOT))
    if response.returncode:
        raise WorkflowError("Slurm did not accept the " + stage + " job:\n" + response.stderr.strip() +
                            "\nThe generated job file is " + str(script))
    raw = response.stdout.strip()
    if not re.fullmatch(r"[0-9]+(?:;[A-Za-z0-9_.-]+)?", raw):
        raise WorkflowError("Slurm returned an unexpected job receipt: " + repr(raw) +
                            ". Check the queue before submitting again.")
    job_id = raw.split(";", 1)[0]
    record = {"stage": stage, "job_id": job_id, "submitted_utc": now(), "script": str(script),
              "log": str(log_pattern).replace("%j", job_id), "project_root": str(ROOT),
              "partition": RESOURCES[stage][0], "description": DESCRIPTIONS[stage]}
    jobs = read_json(ROOT / "workflow/jobs.json", [])
    jobs.append(record)
    write_json(ROOT / "workflow/jobs.json", jobs)
    print("Slurm accepted " + stage + " job " + job_id + ". This is a queue receipt, not completion.")
    print(DESCRIPTIONS[stage])
    print("Resource: " + ("one A100 GPU" if RESOURCES[stage][4] else "CPU only"))
    print("Log: " + record["log"])
    print("Check progress: " + command_text("status"))
    print("Read the latest output: " + command_text("logs", stage))
    print("The submitted job runs independently of this terminal. Do not open an interactive GPU session for it.")
    return record


def cpu_check():
    project_python()
    if str(Path(sys.executable).absolute()) != str((ROOT / ".venv/bin/python").absolute()):
        raise WorkflowError("The check must use the project interpreter. Run: " + command_text("check"))
    print("CPU CHECK: verify environment, checkpoint, recorded data, calculation, and a three-step simulated flight.", flush=True)
    packages = {}
    for name in ("torch", "numpy", "scipy", "gymnasium", "stable_baselines3", "pybullet", "gym_pybullet_drones"):
        module = importlib.import_module(name)
        packages[name] = str(getattr(module, "__version__", "import succeeded"))
        print("Imported " + name + ": " + packages[name], flush=True)
    counts = {}
    for rel, expected in zip(DATA, EXPECTED_EPISODES):
        path = ROOT / rel
        count = sum(1 for _ in path.glob("episode-*.npz"))
        if count != expected:
            raise WorkflowError("Expected " + str(expected) + " recorded episodes in " + str(path) +
                                ", but found " + str(count) + ". The bundled data is incomplete.")
        counts[str(rel)] = count
    import torch
    from dreamnav.model import load_world_model
    from dreamnav.bptt_study import check_calculation
    from dreamnav.config import EnvConfig
    from dreamnav.env import DreamNavEnv
    torch.set_num_threads(1)
    model, _ = load_world_model(ROOT / WORLD, "cpu")
    with torch.inference_mode():
        prediction, risk, _ = model.step(model.mean[None], torch.zeros(1, 4))
    if prediction.shape != (1, 44) or not torch.isfinite(prediction).all() or not torch.isfinite(risk).all():
        raise WorkflowError("The supplied trained prediction network did not produce finite outputs.")
    check_calculation(ROOT / "workflow/check/calculation")
    env = DreamNavEnv(EnvConfig(scenario="challenge", max_steps=3))
    try:
        env.reset(seed=1430900)
        import numpy as np
        for _ in range(3):
            env.step(np.zeros(4, dtype=np.float32))
    finally:
        env.close()
    result = {"status": "complete", "finished_utc": now(), "python": sys.executable,
              "packages": packages, "recorded_episode_counts": counts,
              "simulator_check_course": 1430900, "simulator_steps": 3,
              "meaning": "The installed project executes on CPU. This is not a trained-policy performance result."}
    write_json(state_path("check"), result)
    print("CPU CHECK PASSED. The environment, data, prediction checkpoint, corrected calculation and simulator all executed.")
    return result


def setup_worker():
    preflight("setup")
    run(["bash", ROOT / "setup/bootstrap.sh", "--profile", "gpu"])
    if bundled_data_ready():
        print("The complete recorded training data is bundled in this project; no TAR attachment is needed.", flush=True)
    else:
        archive = read_json(ROOT / "workflow/upload.json")["dataset_archive"]
        run([project_python(), ROOT / "scripts/attach_dreamnav_data.py", archive, "--root", ROOT])
    print("Preparing the training starting-state cache on CPU before any GPU is requested.", flush=True)
    run([project_python(), "-m", "dreamnav.training_cache", "--output", ROOT / CACHE])
    run([project_python(), ROOT / "scripts/experiment.py", "check"])
    print("SETUP COMPLETE. No GPU was allocated for setup. Next: " + command_text("submit-gpu-check"))


def gpu_check_worker():
    require_environment()
    import torch
    if not torch.cuda.is_available():
        raise WorkflowError("The GPU job cannot see CUDA. No long training was started. Check this job's environment and nvidia-smi output.")
    print("GPU: " + torch.cuda.get_device_name(0), flush=True)
    if shutil.which("nvidia-smi"):
        run(["nvidia-smi"])
    output = ROOT / "workflow/gpu-checks" / os.environ["SLURM_JOB_ID"]
    run([project_python(), "-m", "dreamnav.bptt_study", "train", "--output", output,
         "--world", ROOT / WORLD, "--data", *[ROOT / p for p in DATA], "--windows-cache", ROOT / CACHE,
         "--variant", "conditional", "--seed", "0", "--iterations", "10", "--n", "1024",
         "--horizon", "16", "--device", "cuda", "--threads", "4", "--checkpoint-iterations", "0", "10", "--log-every", "5"])
    print("GPU CHECK PASSED: ten actual optimization updates ran on CUDA and saved a movement-policy checkpoint.")
    print("This short check is not a navigation result. Next: " + command_text("submit-train"))


def train_worker():
    require_environment()
    import torch
    if not torch.cuda.is_available():
        raise WorkflowError("The training job does not have a usable allocated GPU.")
    print("TRAINING: 4 versions x 3 seeds; every run uses 18000 updates. GPU: " + torch.cuda.get_device_name(0), flush=True)
    for seed in SEEDS:
        for variant in VARIANTS:
            output = ROOT / FULL / variant / ("seed" + str(seed))
            preserve_unresumable_run(output, variant, seed)
            command = [project_python(), "-m", "dreamnav.bptt_study", "train", "--output", output,
                       "--world", ROOT / WORLD, "--data", *[ROOT / p for p in DATA],
                       "--windows-cache", ROOT / CACHE,
                       "--variant", variant, "--seed", str(seed), "--iterations", "18000", "--n", "1024",
                       "--horizon", "16", "--device", "cuda", "--threads", "8", "--checkpoint-iterations",
                       "0", "250", "500", "1000", "2000", "4000", "8000", "12000", "18000"]
            if (output / "run.json").is_file():
                command.append("--resume")
            run(command)
    require_training()
    print("TRAINING COMPLETE: all 12 final policy checkpoints exist. Next: " + command_text("submit-evaluate"))


def preserve_unresumable_run(output, variant, seed):
    """Keep evidence from a job killed before it could save a recovery state."""
    if not output.exists():
        return None
    try:
        record = read_json(output / "run.json", {})
    except json.JSONDecodeError:
        record = {}
    completed = bool(record.get("complete") and (output / "ckpt-final/policy.pt").is_file())
    if record and ((output / "trainer_state.pt").is_file() or completed):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    destination = ROOT / "workflow/interrupted-training" / (variant + "-seed" + str(seed) + "-" + stamp)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.rename(destination)
    print("Preserved a run interrupted before its first usable recovery state at " + str(destination) +
          ". This run will restart from its original seed.", flush=True)
    return destination


def evaluate_worker():
    require_training()
    base = [project_python(), "-m", "dreamnav.bptt_study"]
    if not (ROOT / FULL / "frozen_study.json").is_file():
        print("EVALUATION 1/4: fly saved checkpoints on 50 development courses.", flush=True)
        run(base + ["evaluate", "--root", ROOT / FULL, "--course-start", "1430000", "--episodes", "50"])
        print("EVALUATION 2/4: select checkpoints from development results and freeze those choices.", flush=True)
        run(base + ["freeze", "--root", ROOT / FULL, "--course-start", "1440000", "--episodes", "150"])
    print("EVALUATION 3/4: fly the fixed choices and final policies on 150 separate confirmation courses.", flush=True)
    run(base + ["confirm", "--root", ROOT / FULL])
    print("EVALUATION 4/4: write tables, graph and readable REPORT.md.", flush=True)
    run(base + ["summarize", "--root", ROOT / FULL])
    require_evaluation()
    print("EVALUATION COMPLETE. Read: " + str(ROOT / FULL / "REPORT.md"))
    print("Next: " + command_text("submit-quantize"))


def quantize_worker():
    require_evaluation()
    output = ROOT / QUANT
    if output.exists():
        if quantization_complete():
            print("A completed quantization report already exists: " + str(output / "REPORT.md"))
            return
        archived = output.with_name("interrupted-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + os.environ["SLURM_JOB_ID"])
        output.rename(archived)
        print("Preserved incomplete earlier quantization files at " + str(archived), flush=True)
    run([project_python(), "-m", "dreamnav.policy_quantization", "--study", ROOT / FULL,
         "--output", output, "--episodes", "50", "--course-start", "1450000"])
    if not quantization_complete():
        raise WorkflowError("Policy quantization returned without its readable report.")
    print("POLICY QUANTIZATION COMPLETE. Read: " + str(output / "REPORT.md"))


def worker(stage):
    if not os.environ.get("SLURM_JOB_ID"):
        raise WorkflowError("This is an internal batch-worker command. Submit it with: " + command_text("submit-" + stage))
    preflight(stage)
    record = {"stage": stage, "status": "running", "started_utc": now(),
              "job_id": os.environ["SLURM_JOB_ID"], "description": DESCRIPTIONS[stage]}
    write_json(state_path(stage), record)
    print("STARTING " + stage.upper() + ": " + DESCRIPTIONS[stage], flush=True)
    print("Project: " + str(ROOT), flush=True)
    try:
        {"setup": setup_worker, "gpu-check": gpu_check_worker, "train": train_worker,
         "evaluate": evaluate_worker, "quantize": quantize_worker}[stage]()
    except BaseException as error:
        record.update(status="failed", finished_utc=now(), error_type=type(error).__name__, error=str(error))
        write_json(state_path(stage), record)
        raise
    record.update(status="complete", finished_utc=now())
    write_json(state_path(stage), record)


def scheduler_states(job_ids):
    """Read queue/accounting state without changing persistent worker records."""
    job_ids = list(dict.fromkeys(job_ids))
    result, warnings = {}, []
    if not job_ids:
        return result, warnings
    joined = ",".join(job_ids)
    if shutil.which("squeue"):
        response = subprocess.run(["squeue", "--noheader", "--jobs", joined, "--format=%i|%T|%R"],
                                  capture_output=True, text=True)
        if response.returncode == 0:
            for line in response.stdout.splitlines():
                fields = line.split("|", 2)
                if len(fields) >= 2 and fields[0].strip() in job_ids:
                    result[fields[0].strip()] = {"state": fields[1].strip(), "source": "squeue",
                                                 "reason": fields[2].strip() if len(fields) == 3 else ""}
        elif "invalid job id" not in response.stderr.lower():
            warnings.append("Queue lookup failed: " + response.stderr.strip())
    if shutil.which("sacct"):
        response = subprocess.run(["sacct", "--noheader", "--parsable2", "--jobs", joined,
                                   "--format=JobIDRaw,State%40,ExitCode"], capture_output=True, text=True)
        if response.returncode == 0:
            for line in response.stdout.splitlines():
                fields = line.split("|")
                if len(fields) >= 3 and fields[0].strip() in job_ids and fields[0].strip() not in result:
                    result[fields[0].strip()] = {"state": fields[1].strip(), "source": "sacct",
                                                 "exit_code": fields[2].strip()}
        else:
            warnings.append("Accounting lookup failed: " + response.stderr.strip())
    return result, warnings


def status():
    print("Project: " + str(ROOT))
    environment = read_json(ROOT / "workflow/environment.json", {})
    print("Environment: " + environment.get("status", "not created"))
    jobs = read_json(ROOT / "workflow/jobs.json", [])
    latest = {stage: next((j for j in reversed(jobs) if j["stage"] == stage), None) for stage in STAGES}
    states, warnings = scheduler_states([j["job_id"] for j in latest.values() if j])
    stopped = {"TIMEOUT", "CANCELLED", "FAILED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED",
               "BOOT_FAIL", "DEADLINE", "REVOKED", "SPECIAL_EXIT"}
    for stage in STAGES:
        state = read_json(state_path(stage), {})
        job = latest[stage]
        label = state.get("status", "not started")
        if job and state.get("job_id") != job["job_id"]:
            label = "submitted; worker has not recorded a start"
        scheduler = states.get(job["job_id"], {}) if job else {}
        actual = scheduler.get("state", "")
        normalized = actual.split()[0].rstrip("+") if actual else ""
        incomplete = bool(job and not (state.get("status") == "complete" and state.get("job_id") == job["job_id"]))
        if incomplete and normalized in stopped:
            label = "incomplete; scheduler reports " + actual
        elif incomplete and normalized == "COMPLETED":
            label = "scheduler finished, but workflow completion was not recorded; inspect the log"
        elif incomplete and scheduler.get("source") == "squeue":
            label = "scheduler " + actual + "; " + label
        elif incomplete and label == "running" and not scheduler:
            label = "completion not recorded; no current scheduler record was available"
        print(stage + ": " + label + (" (latest job " + job["job_id"] + ")" if job else ""))
        if incomplete and normalized in stopped:
            print("  Read " + command_text("logs", stage) + ". Rerun " + command_text("submit-" + stage) +
                  "; saved checkpoints/results are preserved.")
        if state.get("error"):
            print("  Last recorded error: " + state["error"])
    rows = training_progress()
    print("Full training: " + str(sum(r["complete"] for r in rows)) + "/12 runs complete.")
    for row in rows:
        if row["metadata_error"] is not None:
            print("  " + row["variant"] + "/seed" + str(row["seed"]) +
                  ": run.json is incomplete or invalid. The next training job will preserve this directory "
                  "and restart this run from its original seed.")
            continue
        if row["started"] and not row["complete"]:
            print("  " + row["variant"] + "/seed" + str(row["seed"]) + ": last logged update " +
                  str(row["last_update"]) + "/18000; saved recovery update " + str(row["last_saved_update"]) +
                  "/18000. A resumed job starts from the saved recovery state.")
    for rel in (FULL / "REPORT.md", QUANT / "REPORT.md"):
        if (ROOT / rel).is_file():
            print("Report: " + str(ROOT / rel))
    for warning in warnings:
        print(warning)
    print("Read a stage's log with " + command_text("logs", "setup") + " (replace setup with the stage name).")


def logs(stage=None):
    job = latest_job(stage)
    if not job:
        print("No submitted " + (stage + " " if stage else "") + "job is recorded yet.")
        return
    path = Path(job["log"])
    print("Job " + job["job_id"] + " (" + job["stage"] + ") log: " + str(path))
    if not path.is_file():
        print("The log does not exist yet. The job may still be waiting in the queue. Run: " + command_text("status"))
        return
    with path.open(errors="replace") as stream:
        from collections import deque
        print("".join(deque(stream, maxlen=80)).rstrip())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for stage in STAGES:
        p = commands.add_parser("submit-" + stage, help=DESCRIPTIONS[stage])
        if stage == "setup":
            p.add_argument("--dataset", help="Absolute path to the recorded-flight TAR, saved for the CPU setup job")
    commands.add_parser("check", help="Run the installed CPU environment/data/simulator check")
    commands.add_parser("status", help="Show persistent stage state and the live Slurm queue")
    log = commands.add_parser("logs", help="Print the last 80 lines of the latest job log")
    log.add_argument("stage", nargs="?", choices=STAGES)
    internal = commands.add_parser("_run", help=argparse.SUPPRESS)
    internal.add_argument("stage", choices=STAGES)
    args = parser.parse_args(argv)
    # Editable installation should expose dreamnav, but the absolute source root
    # also keeps this wrapper independent of the caller's current directory.
    sys.path.insert(0, str(ROOT))
    try:
        if args.command.startswith("submit-"):
            submit(args.command[len("submit-"):], getattr(args, "dataset", None))
        elif args.command == "check":
            cpu_check()
        elif args.command == "status":
            status()
        elif args.command == "logs":
            logs(args.stage)
        else:
            worker(args.stage)
    except (WorkflowError, OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        print("\nWORKFLOW STOPPED: " + str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
