"""Meaningful scheduler simulations; no real sbatch/scancel calls are made."""
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

from dreamnav_finish import workflow as w


class FakeSlurm:
    def __init__(self):
        self.next_id = 200
        self.active = {}
        self.accounting = {}
        self.submitted = []
        self.released = []
        self.canceled = []
        self.dependencies = {}
        self.reject_stage = None

    def available(self):
        pass

    def snapshot(self, job_ids, since):
        return {"captured_utc": w.utc_now(), "active": copy.deepcopy(self.active),
                "accounting": {jid: copy.deepcopy(row) for jid, row in self.accounting.items() if jid in job_ids},
                "notices": []}

    def submit(self, script, log_pattern, job_name, dependency=None, held=False, begin=None):
        if self.reject_stage and self.reject_stage in job_name:
            raise w.SubmissionRejected("simulated allocation rejection")
        jid = str(self.next_id)
        self.next_id += 1
        record = {"job_id": jid, "name": job_name, "state": "PENDING",
                  "reason": "JobHeldUser" if held else ("Dependency" if dependency else "Resources"), "source": "squeue"}
        self.active[jid] = record
        self.dependencies[jid] = list(dependency or ())
        self.submitted.append({"job_id": jid, "name": job_name, "script": str(script),
                               "text": Path(script).read_text(), "held": held, "begin": begin})
        return jid

    def dependency(self, job_id, after):
        self.dependencies[job_id] = list(after)

    def release(self, job_id):
        if self.active[job_id]["state"] != "PENDING" or self.active[job_id]["reason"] != "JobHeldUser":
            raise w.SchedulerError("not a held pending job")
        self.released.append(job_id)
        self.active[job_id]["reason"] = "Dependency" if self.dependencies.get(job_id) else "Resources"

    def cancel_invalid_pending(self, job_id):
        self.canceled.append(job_id)
        self.finish(job_id, "CANCELLED")

    def finish(self, job_id, state="COMPLETED", exit_code=None):
        previous = self.active.pop(str(job_id), {})
        self.accounting[str(job_id)] = {"job_id": str(job_id), "name": previous.get("name", ""),
                                       "state": state, "exit_code": exit_code or ("0:0" if state == "COMPLETED" else "1:0"),
                                       "reason": "", "source": "sacct"}


class FakeRunner:
    STAGES = w.ORIGINAL_STAGES
    CPU_PARTITION = "cpu-test"
    GPU_PARTITION = "gpu-test"
    ACCOUNT = "test-account"
    RESOURCES = {"setup": (CPU_PARTITION, 4, "12G", "02:00:00", False),
                 "gpu-check": (GPU_PARTITION, 4, "16G", "00:30:00", True),
                 "train": (GPU_PARTITION, 8, "48G", "16:00:00", True),
                 "evaluate": (CPU_PARTITION, 4, "12G", "16:00:00", False),
                 "quantize": (CPU_PARTITION, 4, "12G", "04:00:00", False)}

    def __init__(self, root):
        self.ROOT = root
        self.preflights = []

    def preflight(self, stage):
        self.preflights.append(stage)

    def require_evaluation(self):
        if not self.evaluation_complete():
            raise w.WorkflowError("Evaluation is incomplete")

    def training_progress(self):
        done = (self.ROOT / "training-done").is_file()
        n = int((self.ROOT / "saved-updates").read_text()) if (self.ROOT / "saved-updates").exists() else 0
        return [{"variant": variant, "seed": seed, "complete": done,
                 "started": done or (seed == 0 and variant == "legacy" and n > 0),
                 "last_saved_update": 18000 if done else (n if seed == 0 and variant == "legacy" else 0),
                 "last_update": 18000 if done else (n if seed == 0 and variant == "legacy" else 0),
                 "metadata_error": None}
                for seed in (0, 1, 2) for variant in ("legacy", "conditional", "weighted", "conditional_weighted")]

    def evaluation_complete(self):
        return (self.ROOT / "evaluation-done").is_file()

    def quantization_complete(self):
        return (self.ROOT / "dynamic-done").is_file()


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.root = self.home / "DreamNav_Run"
        self.root.mkdir()
        (self.root / "run.sh").write_text("# unchanged original\n")
        self.pack = self.home / "release"
        self.pack.mkdir()
        (self.pack / "finish.sh").write_text("# immutable wrapper\n")
        self.scheduler = FakeSlurm()
        self.runner = FakeRunner(self.root)
        self.original_source = (self.root / "run.sh").read_bytes()
        self.patcher = patch.object(w, "load_runner", return_value=self.runner)
        self.patcher.start()
        self.validation_module = types.ModuleType("dreamnav_finish.validation")
        self.validation_module.validate_complete = lambda output, project=None, full=True: (self.root / "quant-done").is_file()
        self.validation_patch = patch.dict("sys.modules", {"dreamnav_finish.validation": self.validation_module})
        self.validation_patch.start()

    def tearDown(self):
        self.validation_patch.stop()
        self.patcher.stop()
        self.tmp.cleanup()

    def manager(self):
        return w.Coordinator(self.root, scheduler=self.scheduler, pack_root=self.pack,
                             audit=lambda root: {"source_sha256": "unchanged", "warnings": []},
                             recovery_progress=lambda root: sum(int(row["last_saved_update"]) for row in self.runner.training_progress()))

    def quiet(self, function, *args, **kwargs):
        with redirect_stdout(io.StringIO()):
            return function(*args, **kwargs)

    def state(self):
        return json.loads((self.root / "workflow/finish/control.json").read_text())

    def write(self, relative, value, json_value=False):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) if json_value else value)
        return path

    def marker(self, stage, job_id, status="complete"):
        base = "workflow/stages" if stage in w.ORIGINAL_STAGES else "workflow/finish/stages"
        self.write(base + "/" + stage + ".json", {"stage": stage, "job_id": str(job_id), "status": status,
                                                   "exit_code": 0, "integration_only": stage == "quantization-check",
                                                   "checkpoint_validation_passed": stage == "quantization-check"}, True)

    def original(self, stage, job_id, status="COMPLETED", dependency=None, worker_status="complete"):
        path = self.root / "workflow/jobs.json"
        records = json.loads(path.read_text()) if path.exists() else []
        row = {"stage": stage, "job_id": str(job_id), "submitted_utc": "2026-12-09T00:00:00Z",
               "log": str(self.root / "workflow/logs" / (stage + "-" + str(job_id) + ".log"))}
        if dependency:
            row["depends_on"] = str(dependency)
        records.append(row)
        self.write("workflow/jobs.json", records, True)
        if worker_status:
            self.marker(stage, job_id, worker_status)
        if status in ("PENDING", "RUNNING"):
            self.scheduler.active[str(job_id)] = {"job_id": str(job_id), "name": "dreamnav-" + stage,
                                                   "state": status, "reason": "Dependency" if dependency else "None", "source": "squeue"}
        else:
            self.scheduler.finish(str(job_id), status)

    def prerequisites(self, training=False, evaluation=False):
        self.original("setup", "100")
        self.write("workflow/environment.json", {"status": "ready", "profile": "gpu", "project_root": str(self.root)}, True)
        self.write(".venv/bin/python", "placeholder")
        self.write("workflow/cache/start_windows.pt", "cache")
        self.original("gpu-check", "101")
        self.write("workflow/gpu-checks/101/run.json", {"complete": True, "iterations": 10}, True)
        self.write("workflow/gpu-checks/101/ckpt-final/policy.pt", "policy")
        if training:
            self.original("train", "102")
            self.write("training-done", "1")
        if evaluation:
            self.original("evaluate", "103")
            self.write("evaluation-done", "1")

    def begin(self):
        self.quiet(self.manager().start)
        return self.state()["controller_job_id"]

    def tick(self, job_id=None):
        jid = str(job_id or self.state()["controller_job_id"])
        self.scheduler.active[jid]["state"] = "RUNNING"
        self.scheduler.active[jid]["reason"] = "node"
        with patch.dict(os.environ, {"SLURM_JOB_ID": jid}):
            result = self.quiet(self.manager().tick)
        self.scheduler.finish(jid, "COMPLETED" if result == 0 else "FAILED")
        return self.state()

    def worker_job(self, stage):
        return next(j for j in reversed(self.state()["jobs"]) if j.get("stage") == stage and j.get("role") == "worker")

    def finish_worker(self, stage):
        record = self.worker_job(stage)
        jid = record["job_id"]
        self.marker(stage, jid)
        if stage == "train":
            self.write("training-done", "1")
        elif stage == "evaluate":
            self.write("evaluation-done", "1")
        elif stage == "quantize-static-qat":
            self.write("quant-done", "1")
        self.scheduler.finish(jid)
        return jid

    def test_initial_submission_only_bootstraps_one_cpu_coordinator(self):
        self.prerequisites()
        jid = self.begin()
        self.assertEqual(len(self.scheduler.submitted), 1)
        self.assertNotIn("--gres=gpu", self.scheduler.submitted[0]["text"])
        self.assertIn(jid, self.scheduler.released)
        self.assertEqual((self.root / "run.sh").read_bytes(), self.original_source)
        self.assertEqual(self.state()["plan"], list(w.REQUIRED_STAGES))

    def test_repeated_start_reuses_and_releases_recorded_held_coordinator(self):
        self.prerequisites()
        jid = self.begin()
        self.quiet(self.manager().start)
        self.assertEqual(len(self.scheduler.submitted), 1)
        state = self.state()
        state["jobs"][0]["held"] = True
        self.write("workflow/finish/control.json", state, True)
        self.scheduler.active[jid]["reason"] = "JobHeldUser"
        self.quiet(self.manager().start)
        self.assertEqual(self.scheduler.released.count(jid), 2)
        self.assertFalse(self.state()["jobs"][0]["held"])

    def test_adopts_active_training_and_existing_future_chain(self):
        self.prerequisites()
        self.original("train", "110", "RUNNING", worker_status="running")
        self.original("evaluate", "111", "PENDING", dependency="110", worker_status=None)
        self.original("quantize", "112", "PENDING", dependency="111", worker_status=None)
        jid = self.begin()
        state = self.tick(jid)
        self.assertEqual(len(self.scheduler.submitted), 2)
        self.assertEqual(state["current_worker_job_id"], "110")
        self.assertEqual(self.scheduler.dependencies[state["controller_job_id"]], [jid, "110"])
        self.assertFalse(self.scheduler.canceled)

    def test_new_train_has_repair_gate_and_original_resource_settings(self):
        self.prerequisites()
        first = self.begin()
        state = self.tick(first)
        job = self.worker_job("train")
        text = Path(job["script"]).read_text()
        self.assertIn("repair-training --project", text)
        self.assertLess(text.index("repair-training"), text.index("_run train"))
        self.assertIn("#SBATCH --gres=gpu:1", text)
        self.assertIn("#SBATCH --time=16:00:00", text)
        self.assertIn(job["job_id"], self.scheduler.released)
        self.assertEqual(self.scheduler.dependencies[state["controller_job_id"]], [first, job["job_id"]])
        self.assertEqual(self.scheduler.dependencies[job["job_id"]], [first])
        original = json.loads((self.root / "workflow/jobs.json").read_text())
        self.assertEqual(original[-1]["job_id"], job["job_id"])

    def test_timeout_with_saved_progress_retries_and_without_progress_stops(self):
        self.prerequisites()
        self.begin()
        self.tick()
        job = self.worker_job("train")
        self.write("saved-updates", "250")
        self.scheduler.finish(job["job_id"], "TIMEOUT")
        self.tick()
        retry = self.worker_job("train")
        self.assertNotEqual(job["job_id"], retry["job_id"])
        self.assertEqual(self.state()["retry_counts"]["train"], 1)
        self.scheduler.finish(retry["job_id"], "TIMEOUT")
        self.tick()
        self.assertEqual(self.state()["current_stage"], "export")
        self.assertFalse(self.state()["final_outcome"]["complete"])
        self.assertIn("no new durable", self.state()["final_outcome"]["reason"])

    def test_software_failure_is_archived_not_retried(self):
        self.prerequisites()
        self.original("train", "110", "FAILED", worker_status="failed")
        self.begin()
        self.tick()
        self.assertEqual(self.state()["current_stage"], "export")
        self.assertFalse(any(j["stage"] == "train" for j in self.state()["jobs"]))
        self.assertFalse(self.state()["final_outcome"]["complete"])

    def test_accounting_gap_does_not_duplicate_a_job(self):
        self.prerequisites()
        self.original("train", "110", "RUNNING", worker_status="running")
        self.scheduler.active.pop("110")
        self.begin()
        self.tick()
        self.assertEqual(self.state()["status"], "waiting-for-accounting")
        self.assertFalse(any(j["stage"] == "train" for j in self.state()["jobs"]))

    def test_impossible_old_pending_dependency_is_only_specific_cancellation(self):
        self.prerequisites(training=True)
        self.original("train", "109", "TIMEOUT", worker_status=None)
        # The newer successful training receipt supersedes the failed one.
        self.original("train", "110", "COMPLETED")
        self.original("evaluate", "111", "PENDING", dependency="109", worker_status=None)
        self.scheduler.active["111"]["reason"] = "DependencyNeverSatisfied"
        self.begin()
        self.tick()
        self.assertEqual(self.scheduler.canceled, ["111"])
        self.tick()
        self.assertEqual(self.state()["current_stage"], "evaluate")
        self.assertNotEqual(self.state()["current_worker_job_id"], "111")

    def test_dynamic_quantization_already_running_is_preserved(self):
        self.prerequisites(training=True, evaluation=True)
        self.original("quantize", "114", "RUNNING", worker_status="running")
        self.begin()
        self.tick()
        self.assertEqual(self.state()["current_worker_job_id"], "114")
        self.scheduler.finish("114", "FAILED")
        self.tick()
        self.assertEqual(self.state()["current_stage"], "quantization-check")
        self.assertFalse(self.scheduler.canceled)

    def test_successor_receipt_recovers_when_convenience_mapping_missing(self):
        self.prerequisites()
        jid = self.begin()
        self.scheduler.active[jid]["state"] = "RUNNING"
        with patch.dict(os.environ, {"SLURM_JOB_ID": jid}):
            manager = self.manager()
            manager.initialize()
            with redirect_stdout(io.StringIO()):
                first = manager._successor()
            manager.state["successors"] = {}
            manager.save()
            again = self.manager()
            again.initialize()
            with redirect_stdout(io.StringIO()):
                second = again._successor()
        self.assertEqual(first["job_id"], second["job_id"])
        self.assertEqual(len(self.scheduler.submitted), 2)

    def test_worker_control_audit_never_rewrites_coordinator_state(self):
        self.prerequisites()
        self.begin()
        manager = self.manager()
        manager.initialize()
        before = (self.root / "workflow/finish/control.json").read_bytes()
        manager.audit_now(persist_control=False)
        self.assertEqual(before, (self.root / "workflow/finish/control.json").read_bytes())

    def test_adopted_completed_study_gets_read_only_tensor_validation_before_self_test(self):
        self.prerequisites(training=True, evaluation=True)
        self.begin()
        self.tick()
        job = self.worker_job("quantization-check")
        before = (self.root / "workflow/finish/control.json").read_bytes()
        response = types.SimpleNamespace(returncode=0)
        with patch.dict(os.environ, {"SLURM_JOB_ID": job["job_id"]}):
            with patch.object(w.subprocess, "run", return_value=response) as run:
                self.quiet(self.manager().work, "quantization-check")
        self.assertEqual(run.call_count, 2)
        first = run.call_args_list[0].args[0]
        second = run.call_args_list[1].args[0]
        self.assertIn("repair-training", first)
        self.assertIn("--check-only", first)
        self.assertIn("--self-test", second)
        marker = json.loads((self.root / "workflow/finish/stages/quantization-check.json").read_text())
        self.assertTrue(marker["checkpoint_validation_passed"])
        self.assertEqual(marker["status"], "complete")
        self.assertEqual(before, (self.root / "workflow/finish/control.json").read_bytes())

    def test_read_only_status_does_not_recover_pending_receipt_or_save(self):
        self.prerequisites()
        self.begin()
        state = self.state()
        state["pending_submission"] = {"job_name": "uncertain-name"}
        self.write("workflow/finish/control.json", state, True)
        manager = self.manager()
        manager.initialize(create=False)
        before = (self.root / "workflow/finish/control.json").read_bytes()
        scheduler_before = (self.root / "workflow/finish/scheduler.json").read_bytes()
        self.quiet(manager.print_status)
        self.assertEqual(before, (self.root / "workflow/finish/control.json").read_bytes())
        self.assertEqual(scheduler_before, (self.root / "workflow/finish/scheduler.json").read_bytes())

    def test_worker_accepted_then_receipt_write_crash_is_recovered_without_duplicate(self):
        self.prerequisites()
        initial = self.begin()
        self.scheduler.active[initial]["state"] = "RUNNING"
        with patch.dict(os.environ, {"SLURM_JOB_ID": initial}):
            manager = self.manager()
            manager.initialize()
            with redirect_stdout(io.StringIO()):
                successor = manager._successor()
            with patch.object(manager, "_record_submission", side_effect=RuntimeError("receipt write crash")):
                with self.assertRaisesRegex(RuntimeError, "receipt write crash"):
                    self.quiet(manager.submit, "train", held=True, after=[initial])
        accepted = self.scheduler.submitted[-1]["job_id"]
        self.assertIn("pending_submission", self.state())
        self.scheduler.finish(initial, "NODE_FAIL")
        state = self.tick(successor["job_id"])
        self.assertNotIn("pending_submission", state)
        self.assertEqual(state["current_worker_job_id"], accepted)
        self.assertIn(accepted, self.scheduler.released)
        jobs = [j for j in self.scheduler.submitted if "-train-" in j["name"]]
        self.assertEqual(len(jobs), 1)
        original = json.loads((self.root / "workflow/jobs.json").read_text())
        self.assertEqual(original[-1]["job_id"], accepted)

    def test_unrecorded_successor_recovers_its_own_receipt_before_membership_check(self):
        self.prerequisites()
        initial = self.begin()
        self.scheduler.active[initial]["state"] = "RUNNING"
        with patch.dict(os.environ, {"SLURM_JOB_ID": initial}):
            manager = self.manager()
            manager.initialize()
            with patch.object(manager, "_record_submission", side_effect=RuntimeError("receipt write crash")):
                with self.assertRaisesRegex(RuntimeError, "receipt write crash"):
                    self.quiet(manager._successor)
        successor = self.scheduler.submitted[-1]["job_id"]
        self.scheduler.finish(initial, "NODE_FAIL")
        state = self.tick(successor)
        self.assertNotIn("pending_submission", state)
        self.assertEqual(state["current_stage"], "train")
        self.assertEqual(len([j for j in self.scheduler.submitted if "-train-" in j["name"]]), 1)

    def test_stale_held_flag_on_running_worker_is_not_released_again(self):
        self.prerequisites()
        self.begin()
        self.tick()
        worker = self.worker_job("train")
        state = self.state()
        next(j for j in state["jobs"] if j["job_id"] == worker["job_id"])["held"] = True
        self.write("workflow/finish/control.json", state, True)
        self.scheduler.active[worker["job_id"]]["state"] = "RUNNING"
        self.scheduler.active[worker["job_id"]]["reason"] = "node"
        released = self.scheduler.released.count(worker["job_id"])
        self.tick()
        self.assertEqual(self.scheduler.released.count(worker["job_id"]), released)
        self.assertFalse(self.worker_job("train")["held"])

    def test_read_only_progress_uses_actual_tensor_checkpoint_not_sidecar(self):
        self.prerequisites()
        self.begin()
        manager = self.manager()
        manager.initialize()
        manager.recovery_progress = None
        payload = {"saved_updates": 750, "runs": [{"iteration": 750}]}
        response = types.SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
        with patch.object(w.subprocess, "run", return_value=response) as run:
            self.assertEqual(manager.verified_training_progress(), 750)
        self.assertIn("--progress-only", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["timeout"], 120)
        actual = json.loads((self.root / "workflow/finish/checkpoint_progress.json").read_text())
        self.assertEqual(actual["saved_updates"], 750)

    def test_bounded_scheduler_rejections_produce_partial_archive(self):
        self.prerequisites()
        self.begin()
        self.scheduler.reject_stage = "-train-"
        with patch.object(w, "MAX_COORDINATOR_ERRORS", 1):
            self.tick()
            self.assertNotIn("pending_submission", self.state())
            self.tick()
        self.assertEqual(self.state()["status"], "stopped")
        with zipfile.ZipFile(self.home / "data.zip") as z:
            self.assertFalse(json.loads(z.read("status.json"))["complete"])
        self.assertFalse(any(j["stage"] == "train" for j in self.state()["jobs"]))

    def test_end_to_end_chain_exports_then_terminates(self):
        self.prerequisites()
        self.begin()
        self.tick()
        for stage in ("train", "evaluate", "quantization-check", "quantize-static-qat"):
            self.assertEqual(self.state()["current_stage"], stage)
            self.finish_worker(stage)
            self.tick()
        self.assertEqual(self.state()["current_stage"], "export")
        export = self.worker_job("export")
        self.scheduler.active[export["job_id"]]["state"] = "RUNNING"
        with patch.dict(os.environ, {"SLURM_JOB_ID": export["job_id"]}):
            self.quiet(self.manager().work, "export")
        self.scheduler.finish(export["job_id"])
        self.tick()
        self.assertEqual(self.state()["status"], "complete")
        count = len(self.scheduler.submitted)
        self.tick()  # The final prequeued coordinator observes success and exits.
        self.assertEqual(len(self.scheduler.submitted), count)
        with zipfile.ZipFile(self.home / "data.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertTrue(json.loads(z.read("status.json"))["complete"])
        self.assertEqual((self.root / "run.sh").read_bytes(), self.original_source)

    def test_untracked_active_job_prevents_new_work(self):
        self.prerequisites()
        self.scheduler.active["999"] = {"job_id": "999", "name": "dreamnav-train", "state": "RUNNING", "reason": "node"}
        with self.assertRaisesRegex(w.WorkflowError, "unrecorded"):
            self.quiet(self.manager().start)
        self.assertFalse(self.scheduler.submitted)


class SlurmParsingTests(unittest.TestCase):
    def test_accounting_preserves_cost_fields_and_ignores_batch_substeps(self):
        calls = []

        def command(args, **kwargs):
            calls.append(args)
            if args[0] == "squeue":
                return types.SimpleNamespace(returncode=0, stdout="101|dreamnav-train   |RUNNING|cpu-host\n", stderr="")
            line = ("100|COMPLETED|0:0|dreamnav-setup|None|361|1444|4|12G|120|2026-12-09T10:00:00|"
                    "2026-12-09T10:01:00|2026-12-09T10:07:01|cpu=4,mem=12G,node=1|cpu-host|\n")
            line += "100.batch|COMPLETED|0:0|batch|None|361|1444|4|12G|120|a|b|c|cpu=4|cpu-host|\n"
            return types.SimpleNamespace(returncode=0, stdout=line, stderr="")

        slurm = w.Slurm(user="test-user", runner=command)
        result = slurm.snapshot(["100", "101"], "2026-12-01")
        self.assertEqual(result["active"]["101"]["name"], "dreamnav-train")
        self.assertEqual(set(result["accounting"]), {"100"})
        self.assertEqual(result["accounting"]["100"]["elapsed_seconds"], "361")
        self.assertEqual(result["accounting"]["100"]["allocated_cpu_seconds"], "1444")
        self.assertEqual(result["accounting"]["100"]["time_limit_minutes"], "120")
        self.assertEqual(result["accounting"]["100"]["nodes"], "cpu-host")
        self.assertIn("--starttime", calls[1])
        self.assertIn("2026-12-01", calls[1])

    def test_failed_queue_query_never_means_no_active_jobs(self):
        def failed(args, **kwargs):
            return types.SimpleNamespace(returncode=1, stdout="", stderr="controller unavailable")

        with self.assertRaisesRegex(w.SchedulerError, "Cannot verify"):
            w.Slurm(runner=failed).snapshot(["100"], "2026-12-01")


if __name__ == "__main__":
    unittest.main()
