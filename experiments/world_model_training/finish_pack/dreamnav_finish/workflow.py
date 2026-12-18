"""Persistent Slurm coordination for the existing DreamNav scientific study.

No process in a Jupyter terminal owns the experiment.  Short CPU coordinators
wait in Slurm with afterany dependencies; they never occupy an idle CPU while
a GPU or evaluation job runs.  Every coordinator queues its successor before
advancing work, so ordinary worker failure/timeouts still lead to an archive.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import getpass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid

from .archive import atomic_json, collect_archive, file_sha256, read_json, utc_now


SCHEMA_VERSION = 1
ORIGINAL_STAGES = ("setup", "gpu-check", "train", "evaluate", "quantize")
REQUIRED_STAGES = ("setup", "gpu-check", "train", "evaluate", "quantization-check", "quantize-static-qat")
STAGE_LABELS = {
    "setup": "Original CPU setup", "gpu-check": "Original GPU execution check",
    "train": "Corrected-math study: four arms x three seeds",
    "evaluate": "Original matched development and confirmation evaluations",
    "quantization-check": "Static INT8 / QAT executable self-test (not flight evidence)",
    "quantize-static-qat": "Separate FP32, static PTQ and QAT INT8 flight comparison",
    "quantize": "Earlier dynamic INT8 comparison (supplemental)", "export": "Verified data.zip",
}
FULL = Path("runs/bptt-consistency/full")
QUANT = Path("runs/policy-ptq-qat/full")
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
            "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED", "SPECIAL_EXIT"}
RESOURCE_RETRY = {"TIMEOUT", "PREEMPTED", "NODE_FAIL", "BOOT_FAIL"}
RETRY_LIMITS = {"setup": 1, "gpu-check": 1, "train": 8, "evaluate": 8,
                "quantization-check": 1, "quantize-static-qat": 3, "export": 2}
MAX_ACCOUNTING_WAITS = 20
MAX_COORDINATOR_ERRORS = 4
RECEIPT = re.compile(r"[0-9]+(?:;[A-Za-z0-9_.-]+)?\Z")
JOB_ID = re.compile(r"[0-9]+\Z")
PACK_ROOT = Path(__file__).resolve().parents[1]


class WorkflowError(RuntimeError):
    pass


class SchedulerError(WorkflowError):
    """A read/communication failure; never evidence that a job stopped."""


class SubmissionRejected(SchedulerError):
    """sbatch returned a definite nonzero rejection, rather than an unknown timeout."""


def normalized_state(value):
    return str(value or "").split()[0].rstrip("+") if value else ""


def load_runner(project):
    path = Path(project) / "scripts/experiment.py"
    if not path.is_file() or path.is_symlink() or not (Path(project) / "run.sh").is_file():
        raise WorkflowError("The existing DreamNav runner is missing: " + str(path))
    spec = importlib.util.spec_from_file_location("dreamnav_existing_workflow", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    if tuple(module.STAGES) != ORIGINAL_STAGES:
        raise WorkflowError("The installed runner has an unrecognized stage sequence; it was preserved.")
    return module


def _safe_read(path, default=None):
    try:
        return read_json(path, default)
    except (ValueError, OSError):
        return default


def _require_job_id(value):
    result = str(value)
    if not JOB_ID.fullmatch(result):
        raise WorkflowError("Invalid scalar Slurm job ID: " + repr(value))
    return result


def _q(value):
    return shlex.quote(str(value))


class Slurm:
    """Small, timeout-bounded scheduler interface, replaceable in simulations."""

    def __init__(self, user=None, runner=None):
        self.user = user or getpass.getuser()
        self.runner = runner or subprocess.run

    def command(self, arguments, timeout=40):
        try:
            return self.runner([str(a) for a in arguments], capture_output=True, text=True,
                               timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise SchedulerError("Scheduler command could not complete: {}: {}".format(arguments[0], error)) from error

    def available(self):
        missing = [name for name in ("sbatch", "squeue", "sacct", "scontrol") if not shutil.which(name)]
        if missing:
            raise SchedulerError("Open a terminal in the CPU HPC session. Missing scheduler commands: " + ", ".join(missing))

    def snapshot(self, job_ids, since):
        response = self.command(["squeue", "--noheader", "--user", self.user,
                                 "--format=%i|%100j|%T|%R"])
        if response.returncode:
            raise SchedulerError("Cannot verify the active queue: " + response.stderr.strip())
        active = {}
        for line in response.stdout.splitlines():
            if not line.strip():
                continue
            fields = line.split("|", 3)
            if len(fields) != 4:
                raise SchedulerError("Unexpected squeue record: " + line[:300])
            jid, name, state, reason = [item.strip() for item in fields]
            active[jid] = {"job_id": jid, "name": name, "state": state,
                           "reason": reason, "source": "squeue"}
        accounting, notices = {}, []
        ids = sorted({_require_job_id(value) for value in job_ids}, key=int)
        # Bound command line size for a long experiment with several recoveries.
        for offset in range(0, len(ids), 100):
            selected = ids[offset:offset + 100]
            response = self.command(["sacct", "--noheader", "--parsable2", "--allocations",
                                     "--starttime", since, "--jobs", ",".join(selected),
                                     "--format=JobIDRaw,State%40,ExitCode,JobName%100,Reason%100,ElapsedRaw,CPUTimeRAW,AllocCPUS,ReqMem,TimelimitRaw,Submit,Start,End,AllocTRES%200,NodeList%160"])
            if response.returncode:
                notices.append("Accounting lookup failed: " + response.stderr.strip())
                continue
            for line in response.stdout.splitlines():
                fields = line.split("|")
                if len(fields) < 3 or fields[0].strip() not in selected:
                    continue
                jid = fields[0].strip()
                accounting[jid] = {"job_id": jid, "state": fields[1].strip(),
                                   "exit_code": fields[2].strip(), "source": "sacct",
                                   "name": fields[3].strip() if len(fields) > 3 else "",
                                   "reason": fields[4].strip() if len(fields) > 4 else ""}
                allocation_fields = ("elapsed_seconds", "allocated_cpu_seconds", "allocated_cpus", "requested_memory",
                                     "time_limit_minutes", "submitted", "started", "ended", "allocated_resources", "nodes")
                for index, name in enumerate(allocation_fields, 5):
                    if len(fields) > index:
                        accounting[jid][name] = fields[index].strip()
        return {"captured_utc": utc_now(), "active": active, "accounting": accounting, "notices": notices}

    def submit(self, script, log_pattern, job_name, *, dependency=None, held=False, begin=None):
        command = ["sbatch", "--parsable", "--job-name", job_name, "--output", str(log_pattern)]
        if dependency:
            command += ["--dependency=afterany:" + ":".join(_require_job_id(j) for j in dependency)]
        if held:
            command.append("--hold")
        if begin:
            command += ["--begin", begin]
        command.append(str(script))
        response = self.command(command)
        if response.returncode:
            raise SubmissionRejected("Slurm rejected the job: " + response.stderr.strip())
        raw = response.stdout.strip()
        if not RECEIPT.fullmatch(raw):
            raise SchedulerError("Slurm returned an ambiguous submission receipt: " + repr(raw))
        return raw.split(";", 1)[0]

    def dependency(self, job_id, after):
        response = self.command(["scontrol", "update", "JobId=" + _require_job_id(job_id),
                                 "Dependency=afterany:" + ":".join(_require_job_id(j) for j in after)])
        if response.returncode:
            raise SchedulerError("Could not attach the next coordinator to its jobs: " + response.stderr.strip())

    def release(self, job_id):
        response = self.command(["scontrol", "release", _require_job_id(job_id)])
        if response.returncode:
            raise SchedulerError("Could not release the recorded held job: " + response.stderr.strip())

    def cancel_invalid_pending(self, job_id):
        response = self.command(["scancel", _require_job_id(job_id)])
        if response.returncode:
            raise SchedulerError("Could not retire an impossible pending dependency: " + response.stderr.strip())


class Coordinator:
    def __init__(self, project, *, scheduler=None, pack_root=None, audit=None, recovery_progress=None):
        self.root = Path(project).expanduser().resolve()
        self.directory = self.root / "workflow/finish"
        self.path = self.directory / "control.json"
        self.pack = Path(pack_root or PACK_ROOT).resolve()
        self.scheduler = scheduler or Slurm()
        self.audit = audit
        self.recovery_progress = recovery_progress
        self.runner = None
        self.state = None
        self.snapshot = None
        self.current_job = os.environ.get("SLURM_JOB_ID")

    @contextmanager
    def locked(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        # The earlier helper uses this lock too. Individual old run.sh submit
        # commands do not; never issue those while this coordinator owns a run.
        path = self.root / "workflow/.auto-queue.lock"
        with path.open("a") as handle:
            deadline = time.monotonic() + 45
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise WorkflowError("Another DreamNav submission is still updating its records. No duplicate jobs were submitted.")
                    time.sleep(0.2)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def save(self):
        self.state["updated_utc"] = utc_now()
        atomic_json(self.path, self.state)

    def event(self, action, **details):
        record = {"utc": utc_now(), "action": action, **details}
        self.state.setdefault("events", []).append(record)
        self.save()
        print(action + (": " + str(details.get("message", details.get("stage", ""))) if details else ""), flush=True)

    def initialize(self, create=True):
        if not self.root.is_dir() or not (self.root / "run.sh").is_file():
            raise WorkflowError("Existing project not found at " + str(self.root) + ". The pack does not replace it.")
        existing = read_json(self.path)
        if existing is None:
            self.state = {"schema_version": SCHEMA_VERSION, "project_root": str(self.root),
                          "pack_root": str(self.pack), "created_utc": utc_now(), "status": "new",
                          "run_id": uuid.uuid4().hex, "plan": list(REQUIRED_STAGES), "jobs": [],
                          "events": [], "successors": {}, "attempts": {}, "retry_counts": {},
                          "unknown_counts": {}, "resource_retry_limits": RETRY_LIMITS,
                          "archive_destination": str(self.root.parent / "data.zip")}
            if create:
                self.save()
        else:
            if (existing.get("schema_version") != SCHEMA_VERSION
                    or existing.get("project_root") != str(self.root)
                    or existing.get("plan") != list(REQUIRED_STAGES)):
                raise WorkflowError("Existing automation state is incompatible; no experiment files were replaced.")
            if existing.get("pack_root") != str(self.pack):
                raise WorkflowError("This experiment is already managed by another immutable pack release at " +
                                    str(existing.get("pack_root")) + ". That release and its running jobs were preserved.")
            self.state = existing
        self.runner = load_runner(self.root)

    def audit_now(self, persist_control=True):
        if self.audit is None:
            from .audit import audit_project
            result = audit_project(self.root)
        else:
            result = self.audit(self.root)
        result = dict(result, checked_utc=utc_now())
        atomic_json(self.directory / "audit.json", result)
        if persist_control:
            self.state["audit"] = {"path": str(self.directory / "audit.json"), "checked_utc": result["checked_utc"],
                                   "source_sha256": result.get("source_sha256")}
            self.save()

    def original_records(self):
        records = read_json(self.root / "workflow/jobs.json", [])
        if not isinstance(records, list):
            raise WorkflowError("workflow/jobs.json is not a job list.")
        for item in records:
            if not isinstance(item, dict) or item.get("stage") not in ORIGINAL_STAGES:
                raise WorkflowError("Unrecognized original job record; it was preserved.")
            _require_job_id(item.get("job_id"))
        return records

    def all_records(self):
        result = {}
        for item in self.original_records() + self.state.get("jobs", []):
            result[str(item["job_id"])] = item
        return list(result.values())

    def refresh(self, recover_pending=True, persist=True, check_untracked=True):
        records = self.all_records()
        dates = [str(j.get("submitted_utc", self.state["created_utc"]))[:10] for j in records]
        dates.append((datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d"))
        self.snapshot = self.scheduler.snapshot([j["job_id"] for j in records], min(dates))
        tracked = {str(j["job_id"]): j for j in records}
        pending = self.state.get("pending_submission")
        if pending and recover_pending:
            matches = [j for j in self.snapshot["active"].values() if j.get("name") == pending["job_name"]]
            if len(matches) == 1:
                recovered = dict(pending, job_id=_require_job_id(matches[0]["job_id"]), recovered_receipt=True)
                self._record_submission(recovered)
                tracked[recovered["job_id"]] = recovered
                self.event("Recovered an accepted submission receipt", stage=recovered.get("stage"),
                           job_id=recovered["job_id"])
            else:
                raise WorkflowError("A prior scheduler submission has an uncertain receipt. No job will be duplicated. "
                                    "Its script and journal are preserved in workflow/finish.")
        names = {"dreamnav-" + s for s in ORIGINAL_STAGES}
        prefix = "dnf-" + self.state["run_id"][:6] + "-"
        # The initial query needs all of this user's job names to detect an
        # unrecorded DreamNav submission. Keep only experiment-related entries
        # in saved evidence; unrelated jobs do not belong in data.zip.
        self.snapshot["active"] = {jid: item for jid, item in self.snapshot["active"].items()
                                   if jid in tracked or item.get("name") in names
                                   or item.get("name", "").startswith(prefix)}
        for jid, item in self.snapshot["active"].items():
            if (item.get("name") in names or item.get("name", "").startswith(prefix)) and jid not in tracked:
                message = "An unrecorded DreamNav job is active: {} ({}). No duplicate or replacement was submitted.".format(jid, item.get("name"))
                if check_untracked:
                    raise WorkflowError(message)
                self.snapshot["notices"].append(message)
        if persist:
            atomic_json(self.directory / "scheduler.json", self.snapshot)
        return self.snapshot

    def _record_submission(self, record):
        record = dict(record)
        record.pop("pending", None)
        records = self.state.setdefault("jobs", [])
        if not any(str(j["job_id"]) == str(record["job_id"]) for j in records):
            records.append(record)
        if record.get("role") == "worker" and record["stage"] in ORIGINAL_STAGES:
            original = self.original_records()
            if not any(str(j["job_id"]) == str(record["job_id"]) for j in original):
                original.append({"stage": record["stage"], "job_id": str(record["job_id"]),
                                 "submitted_utc": record["submitted_utc"], "script": record["script"],
                                 "log": record["log_pattern"].replace("%j", str(record["job_id"])),
                                 "project_root": str(self.root), "partition": record["partition"],
                                 "description": STAGE_LABELS[record["stage"]], "submitted_by": "DreamNav Finish Pack"})
                atomic_json(self.root / "workflow/jobs.json", original)
        self.state.pop("pending_submission", None)
        self.save()

    def _script(self, stage, role):
        if role == "coordinator":
            partition, cpus, memory, duration, gpu = self.runner.CPU_PARTITION, 1, "2G", "00:15:00", False
            command = _q(self.pack / "finish.sh") + " tick --project " + _q(self.root)
        elif stage in ORIGINAL_STAGES:
            partition, cpus, memory, duration, gpu = self.runner.RESOURCES[stage]
            commands = []
            if stage in ("train", "evaluate"):
                commands.append(_q(self.pack / "finish.sh") + " repair-training --project " + _q(self.root)
                                + (" --evaluation" if stage == "evaluate" else ""))
            commands.append("exec bash " + _q(self.root / "run.sh") + " _run " + _q(stage))
            command = "\n".join(commands)
        else:
            partition, cpus, memory, gpu = self.runner.CPU_PARTITION, 4, "12G", False
            duration = "16:00:00" if stage == "quantize-static-qat" else ("02:00:00" if stage == "export" else "00:30:00")
            command = "exec " + _q(self.pack / "finish.sh") + " work --stage " + _q(stage) + " --project " + _q(self.root)
        lines = ["#!/usr/bin/env bash", "# Additive DreamNav automation; original scientific source is unchanged.",
                 "#SBATCH --account=" + self.runner.ACCOUNT, "#SBATCH --partition=" + partition,
                 "#SBATCH --cpus-per-task=" + str(cpus), "#SBATCH --mem=" + memory, "#SBATCH --time=" + duration]
        if gpu:
            lines.append("#SBATCH --gres=gpu:1")
        lines += ["set -euo pipefail", "unset PYTHONPATH PYTHONHOME", "export PYTHONUNBUFFERED=1",
                  "cd -- " + _q(self.root), command, ""]
        return "\n".join(lines), partition

    def submit(self, stage, role="worker", *, after=(), held=False, begin=None, predecessor=None):
        if self.state.get("pending_submission"):
            raise WorkflowError("A previous scheduler receipt is still unresolved; another submission would be unsafe.")
        token = uuid.uuid4().hex[:10]
        job_name = "dnf-" + self.state["run_id"][:6] + "-" + ("ctl" if role == "coordinator" else stage) + "-" + token
        scripts = self.directory / "jobs"
        logs = self.directory / "logs"
        scripts.mkdir(exist_ok=True)
        logs.mkdir(exist_ok=True)
        script = scripts / (stage + "-" + token + ".slurm")
        contents, partition = self._script(stage, role)
        script.write_text(contents)
        log_pattern = logs / (stage + "-%j.log")
        progress = (self.verified_training_progress() if stage == "train" else self.progress(stage)) if role == "worker" else None
        record = {"stage": stage, "role": role, "job_name": job_name, "submitted_utc": utc_now(),
                  "script": str(script), "log_pattern": str(log_pattern), "partition": partition,
                  "dependency": list(after), "held": bool(held), "predecessor": predecessor,
                  "progress_at_submission": progress}
        self.state["pending_submission"] = record
        self.save()
        try:
            jid = self.scheduler.submit(script, log_pattern, job_name, dependency=after or None, held=held, begin=begin)
        except SubmissionRejected:
            self.state.pop("pending_submission", None)
            self.save()
            raise
        except SchedulerError:
            # A network timeout can occur after acceptance. Keep the journal;
            # a subsequent coordinator recovers by its unique queue name.
            raise
        record["job_id"] = _require_job_id(jid)
        record["log"] = str(log_pattern).replace("%j", jid)
        self._record_submission(record)
        self.event("Slurm accepted " + stage, stage=stage, job_id=jid, role=role)
        return self.record_for(jid)

    def latest(self, stage):
        records = self.original_records() if stage in ORIGINAL_STAGES else self.state.get("jobs", [])
        return next((j for j in reversed(records) if j.get("stage") == stage and j.get("role", "worker") == "worker"), None)

    def record_for(self, job_id):
        return next((j for j in reversed(self.all_records()) if str(j["job_id"]) == str(job_id)), None)

    def active_stage(self, stage):
        tracked = {str(j["job_id"]): j for j in self.all_records()}
        candidates = [dict(tracked[jid], scheduler=entry) for jid, entry in self.snapshot["active"].items()
                      if jid in tracked and tracked[jid].get("stage") == stage
                      and tracked[jid].get("role", "worker") == "worker"]
        if len(candidates) > 1:
            raise WorkflowError("Multiple active jobs would write " + stage + " results: " +
                                ", ".join(str(j["job_id"]) for j in candidates) + ". They were not modified.")
        return candidates[0] if candidates else None

    def scheduler_record(self, job):
        if not job:
            return {}
        jid = str(job["job_id"])
        return self.snapshot["active"].get(jid) or self.snapshot["accounting"].get(jid, {})

    def stage_record(self, stage):
        path = (self.root / "workflow/stages" if stage in ORIGINAL_STAGES else self.directory / "stages") / (stage + ".json")
        return _safe_read(path, {})

    def complete(self, stage):
        previous = self.latest(stage)
        marker = self.stage_record(stage)
        if marker.get("status") != "complete":
            return False
        if previous and str(marker.get("job_id")) != str(previous["job_id"]):
            return False
        actual = self.scheduler_record(previous)
        normalized = normalized_state(actual.get("state"))
        if normalized and normalized != "COMPLETED":
            return False
        if normalized == "COMPLETED" and actual.get("exit_code") not in (None, "", "0:0"):
            return False
        if stage == "setup":
            environment = _safe_read(self.root / "workflow/environment.json", {})
            return bool(environment.get("status") == "ready" and environment.get("profile") == "gpu"
                        and environment.get("project_root") == str(self.root)
                        and (self.root / ".venv/bin/python").is_file()
                        and (self.root / "workflow/cache/start_windows.pt").is_file())
        if stage == "gpu-check":
            directory = self.root / "workflow/gpu-checks" / str(marker.get("job_id"))
            record = _safe_read(directory / "run.json", {})
            return bool(record.get("complete") and record.get("iterations") == 10
                        and (directory / "ckpt-final/policy.pt").is_file())
        if stage == "train":
            return all(r["complete"] for r in self.runner.training_progress())
        if stage == "evaluate":
            return bool(self.runner.evaluation_complete())
        if stage == "quantization-check":
            return (marker.get("integration_only") is True and marker.get("exit_code") == 0
                    and marker.get("checkpoint_validation_passed") is True)
        if stage == "quantize-static-qat":
            from .validation import validate_complete
            try:
                verdict = validate_complete(self.root / QUANT, project=self.root, full=True)
                return verdict is not False
            except (OSError, ValueError, RuntimeError, KeyError):
                return False
        if stage == "export":
            receipt = _safe_read(self.directory / "archive.json", {})
            path = Path(receipt.get("path", "/nonexistent"))
            return bool(receipt.get("crc_verified") and path.is_file()
                        and path.stat().st_size == receipt.get("bytes")
                        and file_sha256(path) == receipt.get("sha256"))
        if stage == "quantize":
            return bool(self.runner.quantization_complete())
        return False

    def progress(self, stage):
        if stage == "train":
            try:
                rows = self.runner.training_progress()
                return sum(int(row["last_saved_update"]) for row in rows)
            except (ValueError, OSError, TypeError):
                return 0
        if stage == "evaluate":
            directory = self.root / FULL / "evaluation"
            # The original evaluator resumes at complete checkpoint/course-list
            # groups. Partial episode CSVs do not count as saved recovery work.
            return sum(1 for p in directory.rglob("metrics.json") if _safe_read(p, {}).get("complete")) if directory.exists() else 0
        if stage == "quantize-static-qat":
            record = _safe_read(self.root / QUANT / "progress.json", {})
            updates = record.get("qat_completed_updates", {})
            if not isinstance(updates, dict):
                updates = {}
            # A committed flight triplet follows QAT, so one flight dominates
            # the total 6000 QAT updates and the score remains monotone.
            return int(record.get("completed_evaluations", 0)) * 10000 + sum(int(v) for v in updates.values())
        return 0

    def verified_training_progress(self):
        """Read actual tensor checkpoints only after no training worker is active.

        resume_position.json is an informative sidecar. A killed writer may
        leave it behind/ahead/incomplete, so retry decisions cannot trust it.
        The project's existing interpreter reads the checkpoint on CPU through
        the pack's read-only recovery inspector. No model update occurs here.
        """
        if self.recovery_progress is not None:
            value = self.recovery_progress(self.root)
        else:
            command = ["bash", str(self.pack / "finish.sh"), "repair-training", "--project", str(self.root), "--progress-only"]
            try:
                response = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
            except (OSError, subprocess.TimeoutExpired) as error:
                raise WorkflowError("Could not verify the saved training checkpoint before retry: " + str(error)) from error
            if response.returncode:
                raise WorkflowError("Saved training checkpoint verification failed: " + (response.stderr or response.stdout)[-3000:].strip())
            try:
                record = json.loads(response.stdout)
                value = record["saved_updates"]
            except (ValueError, KeyError, TypeError) as error:
                raise WorkflowError("The checkpoint inspector did not return a valid progress record.") from error
            atomic_json(self.directory / "checkpoint_progress.json", dict(record, checked_utc=utc_now()))
        if type(value) is not int or not 0 <= value <= 216000:
            raise WorkflowError("Invalid saved training-update count: " + repr(value))
        return value

    def _successor(self):
        current = _require_job_id(self.current_job)
        existing_id = self.state.setdefault("successors", {}).get(current)
        if not existing_id:
            # Receipt persistence precedes the convenience mapping. If the
            # previous invocation stopped between those writes, adopt the
            # already accepted successor rather than submitting another one.
            found = [j for j in self.state.get("jobs", []) if j.get("role") == "coordinator"
                     and str(j.get("predecessor")) == current]
            if len(found) > 1:
                raise WorkflowError("Multiple recorded successor coordinators require inspection; no new one was submitted.")
            if found:
                existing_id = str(found[0]["job_id"])
                self.state["successors"][current] = existing_id
        if existing_id:
            record = self.record_for(existing_id)
            if not record:
                raise WorkflowError("The recorded next coordinator lost its job receipt.")
            self.state["controller_job_id"] = str(existing_id)
            self.save()
            return record
        record = self.submit("coordinator", "coordinator", after=[current], begin="now+1minute", predecessor=current)
        self.state["successors"][current] = record["job_id"]
        self.state["controller_job_id"] = record["job_id"]
        self.save()
        return record

    def _wait_for(self, job, successor):
        jid = str(job["job_id"])
        self.scheduler.dependency(successor["job_id"], [str(self.current_job), jid])
        successor["dependency"] = [str(self.current_job), jid]
        self.state["current_stage"] = job["stage"]
        self.state["current_worker_job_id"] = jid
        self.state["status"] = "exporting" if job["stage"] == "export" else "waiting"
        observations = self.state.setdefault("attempts", {}).setdefault(job["stage"], {})
        observations.setdefault(jid, {"job_id": jid, "adopted": job.get("submitted_by") != "DreamNav Finish Pack"
                                      and job.get("role") is None,
                                      "initial_progress": job.get("progress_at_submission"), "observed_utc": utc_now()})
        self.save()
        self._release_if_held(job)
        self.state["coordinator_errors"] = 0
        self.event("Waiting in Slurm; no interactive session is required", stage=job["stage"],
                   worker_job_id=jid, coordinator_job_id=successor["job_id"])

    def _release_if_held(self, job):
        if not job.get("held"):
            return
        jid = str(job["job_id"])
        observed = self.snapshot.get("active", {}).get(jid) if self.snapshot else None
        # A coordinator can be killed after release but before saving held=False.
        # Do not attempt to release a job that is already running or waiting for
        # resources; neither condition is the hold created by this pack.
        still_held = (not observed or (normalized_state(observed.get("state")) == "PENDING"
                                      and "JobHeldUser" in observed.get("reason", "")))
        if still_held:
            self.scheduler.release(jid)
        own = self.record_for(jid)
        if own:
            own["held"] = False
        job["held"] = False
        self.save()

    def _dependency_failed(self, job):
        dependency = job.get("depends_on")
        if not dependency:
            return False
        prior = self.record_for(dependency)
        actual = normalized_state(self.scheduler_record(prior).get("state")) if prior else ""
        not_started = str(self.stage_record(job["stage"]).get("job_id")) != str(job["job_id"])
        return bool(not_started and actual in TERMINAL - {"COMPLETED"})

    def _clear_impossible(self, job):
        info = job["scheduler"]
        if (normalized_state(info.get("state")) == "PENDING"
                and "DependencyNeverSatisfied" in info.get("reason", "") and self._dependency_failed(job)):
            self.scheduler.cancel_invalid_pending(job["job_id"])
            self.event("Retired a proven impossible pending dependency", stage=job["stage"], job_id=job["job_id"],
                       failed_dependency=job.get("depends_on"))
            return True
        return False

    def _retry_allowed(self, stage, job, actual):
        state = normalized_state(actual.get("state"))
        if state == "CANCELLED" and self._dependency_failed(job):
            return True, "Prior job never started because its older prerequisite failed"
        if state not in RESOURCE_RETRY:
            return False, "Only resource/host interruption is eligible for automatic retry"
        retries = int(self.state.setdefault("retry_counts", {}).get(stage, 0))
        if retries >= RETRY_LIMITS.get(stage, 0):
            return False, "The bounded automatic retry limit was reached"
        if state == "TIMEOUT":
            if stage not in ("train", "evaluate", "quantize-static-qat", "export"):
                return False, "This short check/setup timed out; repeating it automatically is not justified"
            if stage != "export":
                before = job.get("progress_at_submission")
                if before is None:
                    before = self.state.get("attempts", {}).get(stage, {}).get(str(job["job_id"]), {}).get("initial_progress")
                current = self.verified_training_progress() if stage == "train" else self.progress(stage)
                if current <= (int(before) if before is not None else 0):
                    return False, "The timed-out allocation produced no new durable recovery progress"
        return True, "Resume after " + state

    def _defer_unknown(self, stage, job, successor):
        jid = str(job["job_id"])
        counter = self.state.setdefault("unknown_counts", {}).get(jid, 0) + 1
        self.state["unknown_counts"][jid] = counter
        if counter > MAX_ACCOUNTING_WAITS:
            raise WorkflowError("Job {} ({}) left the queue without a trustworthy terminal accounting record. "
                                "It was not duplicated.".format(jid, stage))
        self.state["status"] = "waiting-for-accounting"
        self.state["current_stage"] = stage
        self.save()
        self.event("Waiting for scheduler accounting", stage=stage, job_id=jid, check=counter,
                   coordinator_job_id=successor["job_id"])

    def _start_archive(self, reason, complete, successor):
        self.state["final_outcome"] = {"complete": bool(complete), "reason": str(reason), "decided_utc": utc_now()}
        self.state["status"] = "exporting"
        self.save()
        existing = self.active_stage("export")
        if existing:
            self._wait_for(existing, successor)
            return
        job = self.submit("export", held=True, after=[str(self.current_job)])
        self._wait_for(job, successor)

    def _handle_export(self, successor):
        active = self.active_stage("export")
        if active:
            self._wait_for(active, successor)
            return
        if self.complete("export"):
            receipt = read_json(self.directory / "archive.json")
            success = bool(self.state.get("final_outcome", {}).get("complete") and receipt.get("complete"))
            self.state["status"] = "complete" if success else "stopped"
            self.state["finished_utc"] = utc_now()
            self.state["archive"] = receipt
            self.state["current_stage"] = None
            self.state["controller_job_id"] = successor["job_id"]
            self.save()
            self.event("DATA ZIP READY", message=str(receipt["path"]), complete=success)
            return
        job = self.latest("export")
        actual = self.scheduler_record(job)
        state = normalized_state(actual.get("state"))
        if job and state not in TERMINAL:
            self._defer_unknown("export", job, successor)
            return
        allowed, reason = self._retry_allowed("export", job, actual) if job else (True, "First export")
        if allowed:
            self.state.setdefault("retry_counts", {})["export"] = self.state.get("retry_counts", {}).get("export", 0) + 1
            self.save()
            retry = self.submit("export", held=True, after=[str(self.current_job)])
            self._wait_for(retry, successor)
        else:
            self.state["status"] = "archive-failed"
            self.state["error"] = "Archive job failed: " + (state or "unknown") + "; " + reason
            self.save()
            self.event("Archive could not be completed", message=self.state["error"])

    def start(self, dry_run=False):
        with self.locked():
            self.initialize()
            self.scheduler.available()
            self.audit_now()
            self.refresh()
            if dry_run:
                self.print_status()
                print("Preview only: no scheduler jobs were submitted.")
                return 0
            if self.state.get("status") in ("complete", "stopped", "archive-failed"):
                self.print_status()
                print("This automation has a terminal result. Existing data and jobs were preserved.")
                return 0 if self.state["status"] == "complete" else 2
            controllers = [j for j in self.state["jobs"] if j.get("role") == "coordinator"
                           and str(j["job_id"]) in self.snapshot["active"]]
            if controllers:
                for controller in controllers:
                    self._release_if_held(controller)
                print("AUTOMATION ALREADY QUEUED. Coordinator job(s): " + ", ".join(str(j["job_id"]) for j in controllers))
                self.print_status()
                return 0
            record = self.submit("coordinator", "coordinator", held=True)
            self.state["controller_job_id"] = record["job_id"]
            self.state["status"] = "queued"
            self.save()
            self.scheduler.release(record["job_id"])
            record["held"] = False
            self.save()
            print("\nAUTOMATION QUEUED. Slurm will continue the full remaining plan without this terminal.")
            print("Existing jobs and completed results will be reused. Static PTQ and QAT will be separate experiments.")
            print("Final or diagnostic archive: " + self.state["archive_destination"])
            print("Check progress: bash " + _q(self.pack / "finish.sh") + " status --project " + _q(self.root))
            return 0

    def tick(self):
        if not self.current_job:
            raise WorkflowError("The coordinator is an internal Slurm job. Use the start command from your CPU terminal.")
        with self.locked():
            self.initialize()
            # A last prequeued successor observes completion and exits. It does
            # not create another successor, so the chain terminates cleanly.
            if self.state.get("status") in ("complete", "stopped", "archive-failed"):
                self.print_status(query=False)
                return 0
            if self.state.get("pending_submission"):
                self.refresh()
            recorded = self.record_for(self.current_job)
            if not recorded or recorded.get("role") != "coordinator":
                raise WorkflowError("This Slurm job is not the recorded DreamNav coordinator.")
            successor = self._successor()
            try:
                self.refresh()
                if self.state.get("final_outcome"):
                    self._handle_export(successor)
                    return 0
                self.audit_now()
                for stage in REQUIRED_STAGES:
                    active = self.active_stage(stage)
                    if active:
                        if self._clear_impossible(active):
                            self._defer_unknown(stage, active, successor)
                        else:
                            self._wait_for(active, successor)
                        return 0
                    if self.complete(stage):
                        continue
                    # The historical dynamic quantizer is not a substitute for
                    # PTQ/QAT. Wait for an existing one, but never start it anew.
                    if stage == "quantization-check":
                        legacy = self.active_stage("quantize")
                        if legacy:
                            if self._clear_impossible(legacy):
                                self._defer_unknown("quantize", legacy, successor)
                            else:
                                self._wait_for(legacy, successor)
                            return 0
                    previous = self.latest(stage)
                    if previous:
                        actual = self.scheduler_record(previous)
                        actual_state = normalized_state(actual.get("state"))
                        if actual_state not in TERMINAL:
                            self._defer_unknown(stage, previous, successor)
                            return 0
                        allowed, why = self._retry_allowed(stage, previous, actual)
                        if not allowed:
                            message = "{} job {} did not produce a verified completion ({}). {}. Inspect its saved log.".format(
                                stage, previous["job_id"], actual_state, why)
                            self.event("Scientific work stopped", stage=stage, message=message)
                            self._start_archive(message, False, successor)
                            return 0
                        counts = self.state.setdefault("retry_counts", {})
                        counts[stage] = counts.get(stage, 0) + 1
                        self.event("Resuming a resource-interrupted stage", stage=stage, reason=why,
                                   previous_job_id=previous["job_id"], retry=counts[stage])
                    if stage in ORIGINAL_STAGES:
                        self.runner.preflight(stage)
                    else:
                        self.runner.require_evaluation()
                    worker = self.submit(stage, held=True, after=[str(self.current_job)])
                    self._wait_for(worker, successor)
                    return 0
                self._start_archive("All required corrected-math, evaluation, static PTQ and QAT experiments passed their completion checks.", True, successor)
                return 0
            except SchedulerError as error:
                self.state["coordinator_errors"] = self.state.get("coordinator_errors", 0) + 1
                self.event("Scheduler communication problem", message=str(error), attempt=self.state["coordinator_errors"])
                if self.state["coordinator_errors"] <= MAX_COORDINATOR_ERRORS:
                    # The prequeued afterany successor will retry after this
                    # short job exits. No compute worker is duplicated.
                    return 0
                return self.emergency_export(str(error))
            except Exception as error:
                self.event("Automation stopped safely", message=type(error).__name__ + ": " + str(error))
                try:
                    if self.snapshot is not None:
                        self._start_archive(type(error).__name__ + ": " + str(error), False, successor)
                        return 0
                except Exception as submit_error:
                    self.event("Could not queue the diagnostic collector", message=str(submit_error))
                return self.emergency_export(str(error))

    def emergency_export(self, reason):
        """Best effort inside an already allocated coordinator after API failure."""
        self.state["final_outcome"] = {"complete": False, "reason": str(reason), "decided_utc": utc_now()}
        self.state["status"] = "stopped"
        self.state["error"] = str(reason)
        self.save()
        try:
            receipt = collect_archive(self.root, self.state["archive_destination"], complete=False, reason=str(reason),
                                      missing_stages=self.missing_stages(), scheduler_snapshot=self.snapshot or {},
                                      pack_root=self.pack, exclude_paths=self.live_logs(), stage_statuses=self.summary())
            self.state["archive"] = receipt
            self.save()
            print("Diagnostic data.zip saved: " + receipt["path"], flush=True)
        except Exception as error:
            self.state["status"] = "archive-failed"
            self.state["archive_error"] = str(error)
            self.save()
            print("Could not create data.zip: " + str(error), file=sys.stderr, flush=True)
        return 2

    def live_logs(self):
        result = []
        for record in self.state.get("jobs", []):
            if record.get("stage") == "export" or str(record.get("job_id")) == str(self.current_job):
                name = record.get("log") or record.get("log_pattern", "").replace("%j", str(record["job_id"]))
                if name:
                    result.append(name)
        return result

    def missing_stages(self):
        result = []
        for stage in REQUIRED_STAGES:
            try:
                done = self.complete(stage) if self.snapshot is not None else self.stage_record(stage).get("status") == "complete"
            except Exception:
                done = False
            if not done:
                result.append(stage)
        return result

    def summary(self):
        result = {}
        for stage in REQUIRED_STAGES + ("quantize", "export"):
            previous = self.latest(stage)
            marker = self.stage_record(stage)
            actual = self.scheduler_record(previous) if self.snapshot is not None else {}
            result[stage] = {"worker_status": marker.get("status", "not started"),
                             "job_id": previous.get("job_id") if previous else None,
                             "scheduler_state": actual.get("state", "unavailable"),
                             "scheduler_reason": actual.get("reason", ""),
                             "exit_code": actual.get("exit_code"), "error": marker.get("error")}
        return result

    def print_status(self, query=True):
        if query and self.snapshot is None:
            try:
                self.refresh(recover_pending=False, persist=False, check_untracked=False)
            except SchedulerError as error:
                print("Scheduler status unavailable: " + str(error))
        print("Project: " + str(self.root))
        print("Automation: " + self.state.get("status", "unknown"))
        for stage, item in self.summary().items():
            if stage == "quantize" and item["job_id"] is None:
                continue
            label = item["worker_status"]
            if item["scheduler_state"] != "unavailable":
                label += "; scheduler " + item["scheduler_state"]
            print("{}: {}{}".format(stage, label, " (job " + str(item["job_id"]) + ")" if item["job_id"] else ""))
            if item["scheduler_reason"]:
                print("  " + item["scheduler_reason"])
            if item["error"]:
                print("  " + item["error"])
        try:
            rows = self.runner.training_progress()
            print("Full training: {}/12 runs; saved updates {}/216000.".format(
                sum(bool(r["complete"]) for r in rows), sum(int(r["last_saved_update"]) for r in rows)))
            for row in rows:
                if row["started"] and not row["complete"]:
                    print("  {}/seed{}: last logged {}, saved {} of 18000 updates".format(
                        row["variant"], row["seed"], row["last_update"], row["last_saved_update"]))
        except Exception as error:
            print("Training progress is being updated or needs inspection: " + str(error))
        progress = _safe_read(self.root / QUANT / "progress.json", {})
        if progress:
            print("PTQ/QAT matched evaluations: {}/{}; saved QAT updates {}.".format(
                progress.get("completed_evaluations", 0), progress.get("expected_evaluations", 450),
                progress.get("qat_completed_updates", {})))
        archive = _safe_read(self.directory / "archive.json", {})
        if archive:
            print("Archive: {} ({}; {:,} bytes)".format(archive.get("path"), archive.get("outcome"), archive.get("bytes", 0)))
        elif self.state.get("status") != "archive-failed":
            print("data.zip will be created automatically after completion or a diagnosed failure.")
        if self.state.get("error"):
            print("Reason: " + self.state["error"])

    def work(self, stage):
        if stage not in ("quantization-check", "quantize-static-qat", "export") or not self.current_job:
            raise WorkflowError("This is an internal recorded Slurm worker.")
        self.initialize()
        job = self.latest(stage)
        if not job or str(job["job_id"]) != str(self.current_job):
            raise WorkflowError("Worker job does not match the latest recorded stage receipt.")
        marker_path = self.directory / "stages" / (stage + ".json")
        marker = {"stage": stage, "job_id": str(self.current_job), "status": "running", "started_utc": utc_now()}
        atomic_json(marker_path, marker)
        print("STARTING " + stage + ": " + STAGE_LABELS[stage], flush=True)
        try:
            if stage == "export":
                try:
                    self.refresh(recover_pending=False, persist=False, check_untracked=False)
                except SchedulerError as error:
                    self.snapshot = _safe_read(self.directory / "scheduler.json", {})
                    self.snapshot = dict({"active": {}, "accounting": {}, "notices": []},
                                         **self.snapshot, collector_notice=str(error))
                outcome = self.state.get("final_outcome", {"complete": False, "reason": "Diagnostic export"})
                missing = self.missing_stages()
                receipt = collect_archive(self.root, self.state["archive_destination"],
                                          complete=bool(outcome.get("complete") and not missing),
                                          reason=outcome.get("reason", ""), missing_stages=missing,
                                          scheduler_snapshot=self.snapshot or {}, pack_root=self.pack,
                                          exclude_paths=self.live_logs(), stage_statuses=self.summary())
                marker["archive"] = receipt
                print("DATA ZIP WRITTEN: " + receipt["path"], flush=True)
            else:
                self.audit_now(persist_control=False)
                python = self.root / ".venv/bin/python"
                if not python.is_file():
                    raise WorkflowError("The installed project interpreter is missing.")
                script = self.pack / "dreamnav_finish/quantization.py"
                command = [str(python), str(script)]
                if stage == "quantization-check":
                    # Adopted completed training/evaluation may have bypassed
                    # our managed repair gate. Validate every saved policy and
                    # checkpoint once, read-only, before any quantization work.
                    self.runner.require_evaluation()
                    gate = ["bash", str(self.pack / "finish.sh"), "repair-training", "--project", str(self.root), "--check-only"]
                    print("Validating all completed study checkpoints (read-only).", flush=True)
                    checked = subprocess.run(gate, cwd=str(self.root), check=False,
                                             env=dict(os.environ, PYTHONUNBUFFERED="1"))
                    if checked.returncode:
                        raise WorkflowError("Completed study checkpoint validation failed with status {}.".format(checked.returncode))
                    marker["checkpoint_validation_passed"] = True
                    command += ["--self-test"]
                    marker["integration_only"] = True
                else:
                    self.runner.require_evaluation()
                    command += ["--project", str(self.root), "--output", str(self.root / QUANT)]
                print("Executing: " + " ".join(_q(a) for a in command), flush=True)
                result = subprocess.run(command, cwd=str(self.root), check=False,
                                        env=dict(os.environ, PYTHONUNBUFFERED="1"))
                marker["exit_code"] = result.returncode
                if result.returncode:
                    raise WorkflowError("The {} program exited with status {}.".format(stage, result.returncode))
                if stage == "quantize-static-qat":
                    from .validation import validate_complete
                    verdict = validate_complete(self.root / QUANT, project=self.root, full=True)
                    if verdict is False:
                        raise WorkflowError("The quantization program returned without verified complete scientific results.")
            marker.update(status="complete", finished_utc=utc_now(), exit_code=0)
            atomic_json(marker_path, marker)
            print(stage.upper() + " COMPLETE", flush=True)
            return 0
        except BaseException as error:
            marker.update(status="failed", finished_utc=utc_now(), error_type=type(error).__name__, error=str(error))
            atomic_json(marker_path, marker)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "tick", "work", "status", "dry-run", "emergency-export"))
    parser.add_argument("--project", type=Path, default=Path.home() / "DreamNav_Run")
    parser.add_argument("--stage", choices=("quantization-check", "quantize-static-qat", "export"))
    parser.add_argument("--reason", default="Requested diagnostic snapshot")
    args = parser.parse_args(argv)
    manager = Coordinator(args.project)
    try:
        if args.command in ("start", "dry-run"):
            return manager.start(dry_run=args.command == "dry-run")
        if args.command == "tick":
            return manager.tick()
        if args.command == "work":
            return manager.work(args.stage)
        manager.initialize(create=args.command != "status")
        if args.command == "emergency-export":
            try:
                manager.refresh()
            except SchedulerError:
                pass
            return manager.emergency_export(args.reason)
        manager.print_status()
        return 0
    except Exception as error:
        print("\nAUTOMATION STOPPED: " + str(error), file=sys.stderr, flush=True)
        # Initial audit/submission errors should still leave a diagnostic ZIP
        # when the project exists. They do not authorize retrying unknown jobs.
        if args.command in ("start", "tick") and manager.state is not None:
            try:
                return manager.emergency_export(type(error).__name__ + ": " + str(error))
            except Exception as archive_error:
                print("Diagnostic export also failed: " + str(archive_error), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
