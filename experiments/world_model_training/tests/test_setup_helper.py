"""Standard-library regression tests for the setup failures shown in the screenshot."""
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

SPEC = importlib.util.spec_from_file_location("dreamnav_setup", Path(__file__).resolve().parents[1] / "scripts" / "dreamnav_setup.py")
setup = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = setup
SPEC.loader.exec_module(setup)


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def project(self, name="uploads/DreamNav_BPTT_Contribution"):
        project = self.root / name
        for filename in setup.PROJECT_FILES:
            path = project / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("test fixture\n")
        return project

    def archive(self, name="DreamNav_BPTT_Contribution (2).zip", prefix="outer/inner/DreamNav_BPTT_Contribution"):
        path = self.root / name
        with zipfile.ZipFile(path, "w") as archive:
            for filename in setup.PROJECT_FILES:
                archive.writestr(prefix + "/" + filename, "fixture:" + filename)
        return path

    def dataset(self, name="dreamnav-datasets(2).tar"):
        path = self.root / name
        with tarfile.open(path, "w") as archive:
            payload = b"episode fixture"
            info = tarfile.TarInfo("data/flights-challenge/train/episode-000000.npz")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        return path

    def test_home_directory_discovery_finds_nested_project(self):
        project = self.project()
        projects, archives, datasets = setup.discover([self.root])
        self.assertEqual(projects, [project])
        self.assertFalse(archives)
        self.assertFalse(datasets)

    def test_nested_zip_extracts_only_the_project_to_new_directory(self):
        archive = setup.inspect_archive(self.archive())
        self.assertEqual(str(archive.prefix), "outer/inner/DreamNav_BPTT_Contribution")
        with redirect_stdout(io.StringIO()):
            project = setup.extract_project(archive)
        self.assertEqual(project, self.root / "DreamNav_BPTT_Contribution")
        self.assertTrue(setup.is_project(project))
        self.assertFalse((project / "outer").exists())

    def test_existing_destination_is_never_overwritten(self):
        archive = setup.inspect_archive(self.archive())
        destination = self.root / "DreamNav_BPTT_Contribution"
        destination.mkdir()
        marker = destination / "my_work.txt"
        marker.write_text("keep me")
        with self.assertRaisesRegex(setup.SetupError, "already exists"):
            setup.extract_project(archive)
        self.assertEqual(marker.read_text(), "keep me")
        self.assertEqual(list(destination.iterdir()), [marker])

    def test_dataset_parentheses_and_spaces_are_preserved(self):
        dataset = self.dataset("dreamnav-datasets (2).tar")
        _, _, found = setup.discover([self.root])
        self.assertEqual(setup.resolve_dataset(found), dataset)

    def test_multiple_projects_are_not_chosen_by_guessing(self):
        self.project("old/DreamNav_BPTT_Contribution")
        self.project("new/DreamNav_BPTT_Contribution")
        projects, archives, _ = setup.discover([self.root])
        with self.assertRaisesRegex(setup.SetupError, "More than one"):
            setup.resolve_project(projects, archives, extract=True)

    def test_explicit_project_resolves_ambiguity(self):
        first = self.project("old/project")
        second = self.project("new/project")
        self.assertEqual(setup.resolve_project([first, second], [], project=second), second)

    def test_multiple_datasets_are_not_chosen_by_guessing(self):
        a, b = self.dataset(), self.dataset("dreamnav-datasets.tar")
        with self.assertRaisesRegex(setup.SetupError, "More than one"):
            setup.resolve_dataset([a, b])

    def test_install_uses_project_cwd_and_current_interpreter_without_shell(self):
        project = self.project()
        python = Path(sys.executable)
        with patch.object(setup.subprocess, "run") as run, redirect_stdout(io.StringIO()):
            run.return_value = subprocess.CompletedProcess([], 0, stdout="3.12\n")
            setup.install(project, python)
        self.assertEqual(run.call_args_list[1].args[0], [str(python), "-m", "pip", "install", "-e", ".[dev]"])
        self.assertEqual(run.call_args_list[1].kwargs["cwd"], str(project))
        self.assertTrue(run.call_args_list[1].kwargs["check"])
        self.assertNotIn("shell", run.call_args_list[1].kwargs)

    def test_attach_uses_absolute_script_dataset_and_project_paths(self):
        project = self.project("uploads/My Project (2)")
        dataset = self.dataset("dreamnav-datasets (2).tar")
        with patch.object(setup.subprocess, "run") as run, redirect_stdout(io.StringIO()):
            setup.attach(project, Path(sys.executable), dataset)
        expected = [sys.executable, str(project / "scripts/attach_dreamnav_data.py"),
                    str(dataset), "--root", str(project)]
        self.assertEqual(run.call_args.args[0], expected)
        self.assertEqual(run.call_args.kwargs["cwd"], str(project))

    def test_dependency_folders_and_excess_depth_are_not_searched(self):
        self.project(".venv/false/project")
        self.project("one/two/three/four/project")
        self.assertEqual(setup.discover([self.root], max_depth=3)[0], [])

    def test_explicit_deeper_search_root_gets_its_own_depth_budget(self):
        project = self.project("one/two/three/four/project")
        projects, _, _ = setup.discover([self.root, self.root / "one/two"], max_depth=3)
        self.assertEqual(projects, [project])

    def test_zip_parent_path_is_rejected(self):
        path = self.archive()
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("../outside.txt", "bad")
        with self.assertRaisesRegex(setup.SetupError, "Unsafe"):
            setup.inspect_archive(path)
        self.assertFalse((self.root.parent / "outside.txt").exists())

    def test_zip_symlink_is_rejected(self):
        path = self.archive()
        with zipfile.ZipFile(path, "a") as archive:
            link = zipfile.ZipInfo("link")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(link, "/tmp/target")
        with self.assertRaisesRegex(setup.SetupError, "symbolic link"):
            setup.inspect_archive(path)

    def test_flat_zip_is_supported(self):
        path = self.root / "DreamNav_flat.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for filename in setup.PROJECT_FILES:
                archive.writestr(filename, "fixture")
        with redirect_stdout(io.StringIO()):
            extracted = setup.extract_project(setup.inspect_archive(path))
        self.assertEqual(extracted, self.root / "DreamNav_flat")
        self.assertTrue(setup.is_project(extracted))

    def test_missing_dataset_reports_exact_bad_path(self):
        missing = self.root / "dreamnav-datasets.tar"
        with self.assertRaisesRegex(setup.SetupError, "does not exist") as error:
            setup.resolve_dataset([], missing)
        self.assertIn(str(missing), str(error.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
