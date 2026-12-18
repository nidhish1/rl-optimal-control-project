"""Installer integrity, preservation and single-paste delivery tests."""
import importlib.util
import hashlib
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
import zipfile


spec = importlib.util.spec_from_file_location("finish_install", Path(__file__).resolve().parents[1] / "install.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def payload(extra=None):
    files = {"finish.sh": b"#!/bin/bash\nexit 0\n", "launch.py": b"print('fixture')\n"}
    if extra:
        files.update(extra)
    manifest = {"format": "dreamnav-parallel-pack-v1", "files": {
        n: {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for n, v in files.items()}}
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for name, value in files.items():
            z.writestr(name, value)
        z.writestr("PACK_MANIFEST.json", json.dumps(manifest))
    return data.getvalue()


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.home = Path(self.temporary.name) / "home with spaces"
        project = self.home / "DreamNav_Run"
        (project / "scripts").mkdir(parents=True)
        (project / "run.sh").write_bytes(b"original runner")
        (project / "scripts/experiment.py").write_bytes(b"original source")
        self.project = project

    def tearDown(self):
        self.temporary.cleanup()

    def test_install_preserves_project_and_repeated_paste_reuses_release(self):
        data = payload()
        first = installer.install_payload(data, self.home)
        second = installer.install_payload(data, self.home)
        self.assertEqual(first, second)
        self.assertEqual((self.project / "run.sh").read_bytes(), b"original runner")
        self.assertEqual((self.project / "scripts/experiment.py").read_bytes(), b"original source")
        wrapper = (self.home / "dreamnav_parallel.sh").read_text()
        self.assertIn(str(first / "finish.sh"), wrapper)
        self.assertTrue((first / "finish.sh").stat().st_mode & stat.S_IXUSR)

    def test_modified_release_is_not_silently_overwritten(self):
        data = payload()
        release = installer.install_payload(data, self.home)
        (release / "launch.py").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "modified"):
            installer.install_payload(data, self.home)
        self.assertEqual((release / "launch.py").read_text(), "changed")

    def test_recompressed_archive_has_same_immutable_release_identity(self):
        original = payload()
        changed = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(original)) as source:
            with zipfile.ZipFile(changed, "w", compression=zipfile.ZIP_DEFLATED) as target:
                for name in reversed(source.namelist()):
                    target.writestr(name, source.read(name))
        self.assertNotEqual(original, changed.getvalue())
        first = installer.install_payload(original, self.home)
        control = self.project / "workflow/finish-parallel/control.json"
        control.parent.mkdir(parents=True)
        control.write_text(json.dumps({"pack_root": str(first)}))
        self.assertEqual(first, installer.install_payload(changed.getvalue(), self.home))

    def test_unrelated_entrypoint_is_preserved(self):
        helper = self.home / "dreamnav_parallel.sh"
        helper.write_text("keep my helper")
        with self.assertRaisesRegex(RuntimeError, "unrelated"):
            installer.install_payload(payload(), self.home)
        self.assertEqual(helper.read_text(), "keep my helper")

    def test_traversal_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Unsafe"):
            installer.install_payload(payload({"../outside": b"bad"}), self.home)
        self.assertFalse((self.home / "outside").exists())

    def test_bad_manifest_hash_is_rejected_before_source_install(self):
        source = zipfile.ZipFile(io.BytesIO(payload()))
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as out:
            for info in source.infolist():
                value = source.read(info)
                if info.filename == "launch.py":
                    value = b"corrupted payload"
                out.writestr(info.filename, value)
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            installer.install_payload(data.getvalue(), self.home)

    def test_symlink_install_root_is_rejected(self):
        outside = Path(self.temporary.name) / "outside"
        outside.mkdir()
        (self.home / "DreamNav_ParallelPack").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "symbolic link"):
            installer.install_payload(payload(), self.home)
        self.assertEqual(list(outside.iterdir()), [])

    def test_missing_project_does_not_reinstall_or_create_it(self):
        new = Path(self.temporary.name) / "empty"
        new.mkdir()
        with self.assertRaisesRegex(RuntimeError, "existing project is missing"):
            installer.install_payload(payload(), new)
        self.assertEqual(list(new.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
