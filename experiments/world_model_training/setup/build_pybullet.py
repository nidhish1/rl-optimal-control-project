#!/usr/bin/env python3
"""Install PyBullet 3.2.7 without an unbounded source-build thread count."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import urllib.request


VERSION = "3.2.7"


def bounded_setup(text, jobs):
    if not 1 <= jobs <= 8:
        raise ValueError("Use between one and eight source-build jobs.")
    original = r"N\s*=\s*2\s*\*\s*multiprocessing\.cpu_count\(\)"
    changed, count = re.subn(original, f"N = {jobs}", text)
    if count != 1:
        raise ValueError("The downloaded PyBullet setup.py does not contain the expected single parallel-build setting.")
    return changed


def numpy_pointer_compatibility(text):
    """Match NumPy 2's typed C API without changing camera data or physics."""
    for name in ("pyRGB", "pyDep", "pySeg"):
        old = f"PyArray_DATA({name})"
        if text.count(old) != 2:
            raise ValueError(f"Expected two PyArray_DATA calls for {name} in PyBullet 3.2.7.")
        text = text.replace(old, f"PyArray_DATA((PyArrayObject *){name})")
    return text


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, destination):
    request = urllib.request.Request(url, headers={"User-Agent": "DreamNav-environment-setup/1"})
    with urllib.request.urlopen(request, timeout=120) as response, Path(destination).open("wb") as stream:
        while chunk := response.read(1024 * 1024):
            stream.write(chunk)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uv", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        installed = importlib.metadata.version("pybullet")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed == VERSION:
        import pybullet
        print(f"PyBullet {VERSION} is already installed and imports successfully.", flush=True)
        return
    wheel_command = [str(args.uv), "pip", "install", "--python", sys.executable,
                     "--no-deps", "--only-binary", ":all:", f"pybullet=={VERSION}"]
    print("Checking for a compatible prebuilt PyBullet wheel.", flush=True)
    wheel = subprocess.run(wheel_command, check=False, capture_output=True, text=True)
    probe_log = root / "workflow/logs/pybullet-wheel-probe.log"
    probe_log.parent.mkdir(parents=True, exist_ok=True)
    probe_log.write_text(wheel.stdout + wheel.stderr)
    if wheel.returncode == 0:
        print("Installed the compatible prebuilt PyBullet wheel.", flush=True)
        return
    print("No prebuilt PyBullet wheel for this Python. Building the source with four compiler jobs.", flush=True)
    metadata_url = f"https://pypi.org/pypi/pybullet/{VERSION}/json"
    with urllib.request.urlopen(metadata_url, timeout=120) as response:
        metadata = json.load(response)
    candidates = [entry for entry in metadata["urls"] if entry["packagetype"] == "sdist"]
    if len(candidates) != 1:
        raise ValueError("Expected one source archive for the pinned PyBullet release.")
    source = candidates[0]
    build = root / ".build" / "pybullet"
    build.mkdir(parents=True, exist_ok=True)
    archive = build / source["filename"]
    if not archive.exists() or sha256(archive) != source["digests"]["sha256"]:
        fetch(source["url"], archive)
    if sha256(archive) != source["digests"]["sha256"]:
        raise ValueError("Downloaded PyBullet archive failed its published SHA-256 check.")
    unpacked = build / "source"
    unpacked.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(unpacked, filter="data")
    setups = sorted(unpacked.glob("*/setup.py"))
    if len(setups) != 1:
        raise ValueError("Expected one top-level setup.py in the pinned PyBullet source.")
    setup = setups[0]
    setup.write_text(bounded_setup(setup.read_text(), args.jobs))
    camera_source = setup.parent / "examples/pybullet/pybullet.c"
    camera_source.write_text(numpy_pointer_compatibility(camera_source.read_text()))
    record = {"version": VERSION, "url": source["url"], "archive_sha256": sha256(archive),
              "build_jobs": args.jobs, "modified_setup_sha256": sha256(setup),
              "modified_camera_api_sha256": sha256(camera_source),
              "modifications": ["Bound the setup.py compiler pool to four jobs.",
                                "Add six PyArrayObject pointer casts required by NumPy 2 headers and strict C compilers. "
                                "These calls access existing camera arrays; physics and navigation code are unchanged."],
              "CC": os.environ.get("CC"), "CXX": os.environ.get("CXX")}
    (root / "workflow" / "pybullet_build.json").write_text(json.dumps(record, indent=2) + "\n")
    command = [str(args.uv), "pip", "install", "--python", sys.executable, "--no-deps",
               "--no-build-isolation", str(setup.parent)]
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
