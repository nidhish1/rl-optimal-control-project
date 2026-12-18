"""Fresh-session, stage-order and scheduler-contract tests without a cluster."""
import importlib.util
from contextlib import redirect_stdout
import io
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SOURCE_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("experiment_workflow", SOURCE_ROOT / "scripts/experiment.py")
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "project with spaces"
        self.root.mkdir()
        self.patch_root = patch.object(workflow, "ROOT", self.root)
        self.patch_root.start()
        self.patch_counts = patch.object(workflow, "EXPECTED_EPISODES", (2, 1))
        self.patch_counts.start()
        for rel, count in zip(workflow.DATA, workflow.EXPECTED_EPISODES):
            directory = self.root / rel
            directory.mkdir(parents=True)
            for index in range(count):
                (directory / ("episode-%06d.npz" % index)).write_bytes(b"fixture")

    def tearDown(self):
        self.patch_counts.stop()
        self.patch_root.stop()
        self.temporary.cleanup()

    def environment(self, profile="gpu"):
        python = self.root / ".venv/bin/python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("fixture")
        workflow.write_json(self.root / "workflow/environment.json", {
            "status": "ready", "project_root": str(self.root), "profile": profile})
        workflow.write_json(workflow.state_path("setup"), {"status": "complete"})
        cache = self.root / workflow.CACHE
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(b"fixture")

    def full_training(self):
        for seed in workflow.SEEDS:
            for variant in workflow.VARIANTS:
                directory = self.root / workflow.FULL / variant / ("seed" + str(seed))
                workflow.write_json(directory / "run.json", {"complete": True, "iterations": 18000})
                (directory / "ckpt-final").mkdir()
                (directory / "ckpt-final/policy.pt").write_bytes(b"fixture")

    def test_status_uses_host_python_from_wrong_directory_before_setup(self):
        (self.root / "scripts").mkdir()
        shutil.copyfile(SOURCE_ROOT / "run.sh", self.root / "run.sh")
        shutil.copyfile(SOURCE_ROOT / "scripts/experiment.py", self.root / "scripts/experiment.py")
        broken = self.root / ".venv/bin/python"
        broken.parent.mkdir(parents=True)
        broken.write_text("#!/bin/sh\nexit 93\n")
        broken.chmod(0o755)
        poison = Path(self.temporary.name) / "old_environment"
        poison.mkdir()
        (poison / "json.py").write_text("raise RuntimeError('wrong environment injected')\n")
        result = subprocess.run(["bash", str(self.root / "run.sh"), "status"],
                                cwd=self.temporary.name, text=True, capture_output=True,
                                env=dict(os.environ, PYTHONPATH=str(poison), PYTHONHOME="/missing/old/python"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Environment: not created", result.stdout)
        self.assertIn(str(self.root), result.stdout)

    def test_cpu_setup_submission_does_not_need_an_environment_or_dataset_tar(self):
        calls = []
        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0, stdout="12345;burst\n", stderr="")
        with patch.object(workflow.shutil, "which", return_value="/usr/bin/sbatch"), \
                patch.object(workflow.subprocess, "run", side_effect=fake_run):
            result = workflow.submit("setup")
        self.assertEqual(result["job_id"], "12345")
        command, kwargs = calls[0]
        self.assertEqual(command[0], "sbatch")
        self.assertEqual(command[command.index("--chdir") + 1], str(self.root))
        self.assertEqual(kwargs["cwd"], str(self.root))
        script = Path(result["script"]).read_text()
        self.assertIn("#SBATCH --partition=n2c48m24", script)
        self.assertNotIn("--gres=gpu", script)
        self.assertIn("_run setup", script)
        syntax = subprocess.run(["bash", "-n", result["script"]], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        self.assertEqual(workflow.latest_job("setup")["log"], str(self.root / "workflow/logs/setup-12345.log"))

    def test_training_cannot_skip_setup_gpu_check_or_cuda_build(self):
        with self.assertRaisesRegex(workflow.WorkflowError, "setup"):
            workflow.preflight("train")
        self.environment(profile="cpu")
        with self.assertRaisesRegex(workflow.WorkflowError, "CPU-only"):
            workflow.preflight("gpu-check")
        self.environment(profile="gpu")
        with self.assertRaisesRegex(workflow.WorkflowError, "gpu-check"):
            workflow.preflight("train")
        workflow.write_json(workflow.state_path("gpu-check"), {"status": "complete"})
        workflow.preflight("train")

    def test_evaluation_and_quantization_need_complete_training_and_evaluation(self):
        self.environment()
        workflow.write_json(workflow.state_path("gpu-check"), {"status": "complete"})
        with self.assertRaisesRegex(workflow.WorkflowError, "Full training is incomplete"):
            workflow.preflight("evaluate")
        self.full_training()
        workflow.preflight("evaluate")
        with self.assertRaisesRegex(workflow.WorkflowError, "evaluation"):
            workflow.preflight("quantize")
        workflow.write_json(self.root / workflow.FULL / "results.json", {
            "final_confirmation_complete": True, "expected_seeds": [0, 1, 2]})
        workflow.write_json(self.root / workflow.FULL / "frozen_study.json", {})
        with self.assertRaisesRegex(workflow.WorkflowError, "REPORT.md"):
            workflow.preflight("quantize")
        (self.root / workflow.FULL / "REPORT.md").write_text("Completed study report")
        workflow.preflight("quantize")
        (self.root / workflow.FULL / "conditional/seed1/ckpt-final/policy.pt").unlink()
        with self.assertRaisesRegex(workflow.WorkflowError, "conditional/seed1"):
            workflow.preflight("quantize")

    def test_setup_prepares_data_cache_before_the_installed_cpu_check(self):
        self.environment()
        commands = []
        with patch.object(workflow, "run", side_effect=lambda command: commands.append(command)):
            workflow.setup_worker()
        self.assertEqual(commands[0][1], self.root / "setup/bootstrap.sh")
        self.assertEqual(commands[1][1:3], ["-m", "dreamnav.training_cache"])
        self.assertEqual(commands[1][-1], self.root / workflow.CACHE)
        self.assertEqual(commands[2][-1], "check")
        self.assertFalse(any("attach_dreamnav_data.py" in str(command) for command in commands))

    def test_an_active_job_is_not_submitted_twice(self):
        workflow.write_json(self.root / "workflow/jobs.json", [{"stage": "setup", "job_id": "17"}])
        with patch.object(workflow.shutil, "which", return_value="/usr/bin/squeue"), \
                patch.object(workflow.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "RUNNING\n", "")):
            with self.assertRaisesRegex(workflow.WorkflowError, "already RUNNING"):
                workflow.submit("setup")

    def test_report_without_completion_record_is_not_treated_as_quantization_complete(self):
        target = self.root / workflow.QUANT
        target.mkdir(parents=True)
        (target / "REPORT.md").write_text("may have been interrupted")
        self.assertFalse(workflow.quantization_complete())
        workflow.write_json(target / "results.json", {"complete": True})
        self.assertFalse(workflow.quantization_complete())
        frozen = self.root / workflow.FULL / "frozen_study.json"
        workflow.write_json(frozen, {"fixed": "selection"})
        workflow.write_json(target / "spec.json", {
            "integration_test": False, "variant": "conditional",
            "courses": {"layout_ids": list(range(1450000, 1450050))},
            "frozen_study_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest()})
        workflow.write_json(target / "results.json", {
            "complete": True, "integration_test": False,
            "navigation": {"training_seeds": [0, 1, 2], "course_count": 50}})
        self.assertTrue(workflow.quantization_complete())
        workflow.write_json(frozen, {"changed": "selection"})
        self.assertFalse(workflow.quantization_complete())

    def test_worker_failure_leaves_persistent_diagnostics(self):
        with patch.dict(os.environ, {"SLURM_JOB_ID": "501"}), \
                patch.object(workflow, "preflight"), \
                patch.object(workflow, "setup_worker", side_effect=RuntimeError("compiler failed")):
            with self.assertRaisesRegex(RuntimeError, "compiler failed"):
                workflow.worker("setup")
        state = workflow.read_json(workflow.state_path("setup"))
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["job_id"], "501")
        self.assertEqual(state["error"], "compiler failed")

    def test_legacy_all_runner_rejects_mixed_gpu_and_cpu_execution(self):
        result = subprocess.run(["bash", str(SOURCE_ROOT / "scripts/run_bptt_study.sh")],
                                cwd=self.temporary.name, text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("setup/evaluation use CPU and training uses GPU", result.stderr)
        self.assertIn("submit-train", result.stderr)
        self.assertIn("submit-evaluate", result.stderr)

    def test_all_shell_entrypoints_are_syntactically_valid(self):
        for name in ("run.sh", "scripts/run_bptt_study.sh", "scripts/submit_bptt_study.sh",
                     "scripts/bptt_study.slurm", "scripts/bptt_study_evaluate.slurm"):
            with self.subTest(name=name):
                result = subprocess.run(["bash", "-n", str(SOURCE_ROOT / name)], text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_timeout_status_overrides_stale_running_record_without_mutating_it(self):
        record = {"status": "running", "job_id": "501"}
        workflow.write_json(workflow.state_path("train"), record)
        workflow.write_json(self.root / "workflow/jobs.json", [{"stage": "train", "job_id": "501"}])
        directory = self.root / workflow.FULL / "conditional/seed0"
        workflow.write_json(directory / "run.json", {"complete": False, "iterations": 18000})
        workflow.write_json(directory / "resume_position.json", {"iteration": 250, "target_iterations": 18000})
        (directory / "rollouts.csv").write_text("iteration," + ",".join(["field"] * 13) + "\n" +
                                               "350," + ",".join(["0"] * 13) + "\n351,unfinished")
        output = io.StringIO()
        with patch.object(workflow, "scheduler_states", return_value=({"501": {
                "state": "TIMEOUT", "source": "sacct", "exit_code": "0:15"}}, [])), redirect_stdout(output):
            workflow.status()
        value = output.getvalue()
        self.assertIn("train: incomplete; scheduler reports TIMEOUT", value)
        self.assertIn("submit-train", value)
        self.assertIn("last logged update 350/18000", value)
        self.assertIn("saved recovery update 250/18000", value)
        self.assertEqual(workflow.read_json(workflow.state_path("train")), record)

    def test_scheduler_completed_without_worker_receipt_does_not_claim_success(self):
        workflow.write_json(self.root / "workflow/jobs.json", [{"stage": "setup", "job_id": "9"}])
        output = io.StringIO()
        with patch.object(workflow, "scheduler_states", return_value=({"9": {
                "state": "COMPLETED", "source": "sacct", "exit_code": "0:0"}}, [])), redirect_stdout(output):
            workflow.status()
        self.assertIn("workflow completion was not recorded", output.getvalue())
        self.assertNotIn("setup: complete", output.getvalue())

    def test_live_queue_state_takes_precedence_over_old_accounting_steps(self):
        responses = [subprocess.CompletedProcess([], 0, "51|RUNNING|node1\n", ""),
                     subprocess.CompletedProcess([], 0, "51|PREEMPTED|0:15\n51.batch|FAILED|1:0\n52|CANCELLED by 99|0:15\n", "")]
        with patch.object(workflow.shutil, "which", return_value="scheduler"), \
                patch.object(workflow.subprocess, "run", side_effect=responses):
            result, warnings = workflow.scheduler_states(["51", "52"])
        self.assertEqual(result["51"]["state"], "RUNNING")
        self.assertEqual(result["52"]["state"], "CANCELLED by 99")
        self.assertNotIn("51.batch", result)
        self.assertEqual(warnings, [])

    def test_run_killed_before_first_recovery_is_preserved_before_restart(self):
        output = self.root / workflow.FULL / "conditional/seed0"
        workflow.write_json(output / "run.json", {"complete": False, "iterations": 18000})
        (output / "log.txt").write_text("was killed during startup")
        with patch.dict(os.environ, {"SLURM_JOB_ID": "600"}):
            archived = workflow.preserve_unresumable_run(output, "conditional", 0)
        self.assertFalse(output.exists())
        self.assertEqual((archived / "log.txt").read_text(), "was killed during startup")
        self.assertEqual(archived.parent, self.root / "workflow/interrupted-training")

    def test_existing_recovery_state_or_completed_policy_is_never_moved(self):
        output = self.root / workflow.FULL / "conditional/seed0"
        workflow.write_json(output / "run.json", {"complete": False})
        (output / "trainer_state.pt").write_bytes(b"saved optimizer and RNG")
        self.assertIsNone(workflow.preserve_unresumable_run(output, "conditional", 0))
        self.assertTrue(output.is_dir())
        (output / "trainer_state.pt").unlink()
        workflow.write_json(output / "run.json", {"complete": True})
        (output / "ckpt-final").mkdir()
        (output / "ckpt-final/policy.pt").write_bytes(b"finished")
        self.assertIsNone(workflow.preserve_unresumable_run(output, "conditional", 0))

    def test_purged_interrupted_job_does_not_block_a_restart(self):
        workflow.write_json(workflow.state_path("setup"), {"status": "running", "job_id": "17"})
        workflow.write_json(self.root / "workflow/jobs.json", [{"stage": "setup", "job_id": "17"}])
        responses = [subprocess.CompletedProcess([], 1, "", "squeue: error: Invalid job id specified"),
                     subprocess.CompletedProcess([], 0, "18\n", "")]
        with patch.object(workflow.shutil, "which", return_value="scheduler"), \
                patch.object(workflow.subprocess, "run", side_effect=responses):
            result = workflow.submit("setup")
        self.assertEqual(result["job_id"], "18")

    def test_missing_evaluation_report_can_be_rebuilt_without_reselecting_checkpoints(self):
        self.environment()
        workflow.write_json(workflow.state_path("gpu-check"), {"status": "complete"})
        self.full_training()
        target = self.root / workflow.FULL
        workflow.write_json(target / "results.json", {
            "final_confirmation_complete": True, "expected_seeds": [0, 1, 2]})
        workflow.write_json(target / "frozen_study.json", {"choices": "already fixed"})
        frozen_before = (target / "frozen_study.json").read_bytes()
        self.assertFalse(workflow.evaluation_complete())
        with patch.object(workflow.shutil, "which", side_effect=lambda name: "/usr/bin/sbatch" if name == "sbatch" else None), \
                patch.object(workflow.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "700\n", "")):
            submitted = workflow.submit("evaluate")
        self.assertEqual(submitted["job_id"], "700")

        commands = []
        def replay(command):
            commands.append(command)
            if command[3] == "summarize":
                (target / "REPORT.md").write_text("Rebuilt completed study report")
        with patch.object(workflow, "run", side_effect=replay):
            workflow.evaluate_worker()
        self.assertEqual([command[3] for command in commands], ["confirm", "summarize"])
        self.assertEqual((target / "frozen_study.json").read_bytes(), frozen_before)
        self.assertTrue(workflow.evaluation_complete())
        workflow.preflight("quantize")
        with patch.object(workflow.shutil, "which", side_effect=lambda name: "/usr/bin/sbatch" if name == "sbatch" else None), \
                patch.object(workflow.subprocess, "run") as scheduler:
            self.assertIsNone(workflow.submit("evaluate"))
            scheduler.assert_not_called()

    def test_corrupt_run_metadata_allows_status_resubmission_and_preserved_restart(self):
        self.environment()
        workflow.write_json(workflow.state_path("gpu-check"), {"status": "complete"})
        self.full_training()
        output = self.root / workflow.FULL / "conditional/seed0"
        interrupted_bytes = b'{"complete": false, "iterations": '
        (output / "run.json").write_bytes(interrupted_bytes)
        (output / "trainer_state.pt").write_bytes(b"state with unusable run metadata")
        rows = workflow.training_progress()
        interrupted = next(row for row in rows if row["variant"] == "conditional" and row["seed"] == 0)
        self.assertFalse(interrupted["complete"])
        self.assertTrue(interrupted["started"])
        self.assertIsNotNone(interrupted["metadata_error"])
        self.assertEqual(sum(row["complete"] for row in rows), 11)
        status_output = io.StringIO()
        with redirect_stdout(status_output):
            workflow.status()
        self.assertIn("Full training: 11/12 runs complete.", status_output.getvalue())
        self.assertIn("run.json is incomplete or invalid", status_output.getvalue())
        with patch.object(workflow.shutil, "which", side_effect=lambda name: "/usr/bin/sbatch" if name == "sbatch" else None), \
                patch.object(workflow.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "701\n", "")):
            submitted = workflow.submit("train")
        self.assertEqual(submitted["job_id"], "701")
        self.assertEqual((output / "run.json").read_bytes(), interrupted_bytes)
        with patch.dict(os.environ, {"SLURM_JOB_ID": "701"}):
            archived = workflow.preserve_unresumable_run(output, "conditional", 0)
        self.assertFalse(output.exists())
        self.assertEqual((archived / "run.json").read_bytes(), interrupted_bytes)
        self.assertEqual((archived / "trainer_state.pt").read_bytes(), b"state with unusable run metadata")


if __name__ == "__main__":
    unittest.main()
