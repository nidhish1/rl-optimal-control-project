"""Checks for errors that previously made environment setup unreliable."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def module(name):
    path = ROOT / "setup" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_{name}_module", path)
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    return instance


def test_pybullet_build_limits_cpu_count_without_modifying_other_code():
    build = module("build_pybullet")
    original = "before = 1\n  N = 2*multiprocessing.cpu_count()  # parallel builds\nafter = 2\n"
    assert build.bounded_setup(original, 4) == "before = 1\n  N = 4  # parallel builds\nafter = 2\n"


@pytest.mark.parametrize("text", ["N = 42", "N=2*multiprocessing.cpu_count()\nN=2*multiprocessing.cpu_count()"])
def test_pybullet_build_rejects_unrecognized_source(text):
    with pytest.raises(ValueError, match="expected single"):
        module("build_pybullet").bounded_setup(text, 4)


def test_numpy_c_api_casts_only_six_known_camera_array_accesses():
    build = module("build_pybullet")
    original = "\n".join(f"memcpy(PyArray_DATA({name}), data, size);" for name in ("pyRGB", "pyDep", "pySeg") for _ in range(2))
    fixed = build.numpy_pointer_compatibility(original)
    assert fixed.count("(PyArrayObject *)") == 6
    assert fixed.replace("(PyArrayObject *)", "") == original


def test_numpy_c_api_patch_rejects_unexpected_source():
    with pytest.raises(ValueError, match="Expected two"):
        module("build_pybullet").numpy_pointer_compatibility("other source")


def identity_module(tmp_path, base=None, version=(3, 12, 12)):
    verify = module("verify_environment")
    verify.sys = SimpleNamespace(version_info=version, prefix=str(tmp_path / ".venv"),
                                 base_prefix=str(base or tmp_path / ".python/cpython-3.12.12"),
                                 executable=str(tmp_path / ".venv/bin/python"))
    return verify


def test_environment_identity_rejects_old_external_venv(tmp_path):
    verify = identity_module(tmp_path, base=tmp_path.parent / "vanished-previous-session")
    with pytest.raises(ValueError, match="old environment"):
        verify.interpreter_identity(tmp_path)


def test_environment_identity_requires_pinned_python(tmp_path):
    with pytest.raises(ValueError, match="3.12.12"):
        identity_module(tmp_path, version=(3, 13, 0)).interpreter_identity(tmp_path)


def test_environment_identity_is_project_local(tmp_path):
    value = identity_module(tmp_path).interpreter_identity(tmp_path)
    assert value["python_path"] == str(tmp_path / ".venv/bin/python")
    assert value["project_root"] == str(tmp_path)


def test_failed_runtime_check_never_marks_environment_ready(tmp_path, monkeypatch):
    verify = identity_module(tmp_path)
    verify.__file__ = str(tmp_path / "setup/verify_environment.py")
    monkeypatch.setattr(verify, "recipe_hash", lambda root: "recipe")
    def failure(root, profile):
        raise ImportError("missing simulator library")
    monkeypatch.setattr(verify, "verify_runtime", failure)
    with pytest.raises(SystemExit) as error:
        verify.main(["--profile", "cpu", "--log", str(tmp_path / "setup.log")])
    assert error.value.code == 1
    record = json.loads((tmp_path / "workflow/environment.json").read_text())
    assert record["status"] == "failed"
    assert "missing simulator library" in record["error"]


def test_pinned_environment_definition_contains_gpu_and_cpu_builds():
    definition = json.loads((ROOT / "setup/environment.json").read_text())
    assert definition["gpu_profile"]["torch"] == "2.14.0+cu126"
    assert definition["cpu_profile"]["torch"] == "2.14.0+cpu"
    assert definition["ready_record"] == "workflow/environment.json"
