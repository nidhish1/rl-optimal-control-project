import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from dreamnav_finish import archive


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.project = self.home / "DreamNav_Run"
        self.project.mkdir()
        self.write("run.sh", "#!/bin/bash\n")
        self.write("dreamnav/bptt_consistency.py", "# corrected source\n")
        self.write("runs/bptt-consistency/full/conditional/seed0/rollouts.csv", "iteration,loss\n250,0.2\n")
        self.write("runs/policy-ptq-qat/full/REPORT.md", "# result\n")
        self.write("workflow/logs/train-101.log", "saved 250\n")
        self.write("data/flights-challenge/train/manifest.json", "{}")
        self.write("data/flights-challenge/train/episode-0001.npz", "RAW_DATA_EXCLUDED")
        self.write("workflow/cache/start_windows.pt", "CACHE_EXCLUDED")
        self.write(".venv/credentials.txt", "ENV_EXCLUDED")
        self.write("runs/unrelated/private.txt", "UNRELATED_EXCLUDED")
        (self.home / "private.txt").write_text("HOME_SECRET_EXCLUDED")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, content):
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_complete_archive_hashes_and_allowlist(self):
        result = archive.collect_archive(self.project, complete=True, reason="All checks passed")
        path = Path(result["path"])
        self.assertTrue(result["complete"])
        self.assertEqual(result["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        with zipfile.ZipFile(path) as z:
            self.assertIsNone(z.testzip())
            names = z.namelist()
            self.assertIn("DreamNav_Run/runs/policy-ptq-qat/full/REPORT.md", names)
            self.assertIn("DreamNav_Run/data/flights-challenge/train/manifest.json", names)
            for value in ("episode-0001.npz", "start_windows.pt", "credentials.txt", "private.txt"):
                self.assertFalse(any(value in name for name in names))
            status = json.loads(z.read("status.json"))
            self.assertTrue(status["complete"])
            manifest = json.loads(z.read("manifest.json"))
            for entry in manifest["files"]:
                payload = z.read(entry["path"])
                self.assertEqual(entry["bytes"], len(payload))
                self.assertEqual(entry["sha256"], hashlib.sha256(payload).hexdigest())

    def test_shipped_verification_log_and_xml_match_pack_manifest(self):
        pack = self.home / "finish-release"
        evidence = {
            "verification/tests.log": b"93 passed\n",
            "verification/tests.xml": b'<testsuite tests="93" failures="0"/>\n',
            "verification/results.json": b'{"complete":true}\n',
        }
        for relative, payload in evidence.items():
            path = pack / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        manifest = {"files": {name: {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                              for name, payload in evidence.items()}}
        (pack / "PACK_MANIFEST.json").write_text(json.dumps(manifest))
        self.write("scripts/unrelated.log", "not an original source file")
        self.write("scripts/unrelated.xml", "not an original source file")
        result = archive.collect_archive(self.project, pack_root=pack, complete=True)
        with zipfile.ZipFile(result["path"]) as z:
            recorded = json.loads(z.read("finish_pack/PACK_MANIFEST.json"))
            for name, identity in recorded["files"].items():
                payload = z.read("finish_pack/" + name)
                self.assertEqual(payload, evidence[name])
                self.assertEqual(len(payload), identity["bytes"])
                self.assertEqual(hashlib.sha256(payload).hexdigest(), identity["sha256"])
            self.assertNotIn("DreamNav_Run/scripts/unrelated.log", z.namelist())
            self.assertNotIn("DreamNav_Run/scripts/unrelated.xml", z.namelist())
        self.assertTrue(result["complete"])

    def test_existing_unrecognized_archive_preserved(self):
        destination = self.home / "data.zip"
        destination.write_bytes(b"user's earlier archive")
        result = archive.collect_archive(self.project, complete=False, reason="Failure diagnostics")
        self.assertFalse(result["complete"])
        backup = Path(result["preserved_existing_archive"])
        self.assertEqual(backup.read_bytes(), b"user's earlier archive")
        self.assertTrue(zipfile.is_zipfile(destination))

    def test_symlink_not_followed_and_completeness_downgraded(self):
        (self.project / "workflow/leak.log").symlink_to(self.home / "private.txt")
        result = archive.collect_archive(self.project, complete=True)
        self.assertFalse(result["complete"])
        with zipfile.ZipFile(result["path"]) as z:
            self.assertFalse(any("leak.log" in name for name in z.namelist()))
            self.assertIn("symbolic link", z.read("manifest.json").decode())

    def test_mutating_file_is_captured_but_never_claimed_complete(self):
        original = archive._copy_member

        def unstable(z, name, path):
            record = original(z, name, path)
            if name.endswith("rollouts.csv"):
                record["stable_during_copy"] = False
            return record

        with patch.object(archive, "_copy_member", side_effect=unstable):
            result = archive.collect_archive(self.project, complete=True)
        self.assertFalse(result["complete"])
        with zipfile.ZipFile(result["path"]) as z:
            status = json.loads(z.read("status.json"))
            warning = next(item for item in status["warnings"] if item["kind"] == "changed_during_copy")
            self.assertEqual(len(warning["paths"]), 1)

    def test_live_collector_log_and_temporary_files_excluded(self):
        live = self.write("workflow/finish/logs/export-300.log", "still writing")
        self.write("workflow/finish/control.json.writing-abc", "partial")
        self.write("runs/bptt-consistency/full/conditional/seed0/trainer_state.tmp.pt", "partial tensor")
        self.write("runs/bptt-consistency/full/conditional/seed0/resume_position.json.writing", "partial json")
        self.write("runs/policy-ptq-qat/full/.progress.json.ab12cd34", "atomic temp")
        self.write("runs/policy-ptq-qat/full/attempts/interrupted/course.json", "diagnostic evidence")
        result = archive.collect_archive(self.project, exclude_paths=[live], complete=True)
        with zipfile.ZipFile(result["path"]) as z:
            self.assertFalse(any("export-300" in name or ".writing" in name or ".tmp." in name
                                 or "/.progress" in name for name in z.namelist()))
            self.assertIn("DreamNav_Run/runs/policy-ptq-qat/full/attempts/interrupted/course.json", z.namelist())
        self.assertTrue(result["complete"])

    def test_failed_zip_verification_does_not_replace_existing(self):
        destination = self.home / "data.zip"
        destination.write_bytes(b"preserve")
        with patch.object(zipfile.ZipFile, "testzip", return_value="bad-file"):
            with self.assertRaisesRegex(ValueError, "CRC"):
                archive.collect_archive(self.project)
        self.assertEqual(destination.read_bytes(), b"preserve")
        self.assertFalse(list(self.home.glob("data.zip.writing-*")))

    def test_destination_symlink_is_refused(self):
        (self.home / "data.zip").symlink_to(self.home / "private.txt")
        with self.assertRaisesRegex(ValueError, "symbolic-link"):
            archive.collect_archive(self.project)
        self.assertEqual((self.home / "private.txt").read_text(), "HOME_SECRET_EXCLUDED")


if __name__ == "__main__":
    unittest.main()
