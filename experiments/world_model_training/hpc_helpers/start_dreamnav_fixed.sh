#!/usr/bin/env bash
# Upload this starter and DreamNav_Run.zip inside the CPU Jupyter session's home folder.
# Filesystem-compatible starter for the same verified release.
# The original archive checksum and size are unchanged.
set -euo pipefail
expected_sha='eb30f418b6fb387d06a36d9eb658c090ea442ec2b7aef233fed8976dffd9e9ec'
expected_size='393783982'
unset PYTHONPATH PYTHONHOME
starter_python=''
for candidate in python3 python python3.12 python3.11 python3.10 python3.9 python3.8; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
    starter_python="$(command -v "$candidate")"
    break
  fi
done
if [[ -z "$starter_python" ]]; then
  printf 'FILES NOT INSTALLED: this terminal has no usable Python 3.8 or newer. Open the Terminal inside the CPU Jupyter session, where its Python is available, and run this starter again.\n' >&2
  exit 2
fi
"$starter_python" -u - "$HOME" "$expected_sha" "$expected_size" <<'DREAMNAV_INSTALLER_PYTHON'
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tempfile
import zipfile

BUNDLE_ID = "dreamnav-ordered-20261209"
ARCHIVE_ROOT = "DreamNav_Run"
REQUIRED = (
    "bundle_manifest.json", "run.sh", "pyproject.toml", "scripts/experiment.py",
    "setup/bootstrap.sh", "setup/environment.json", "setup/requirements-linux.txt",
    "setup/build_pybullet.py", "setup/verify_environment.py", "dreamnav/bptt_study.py",
    "dreamnav/training_cache.py", "dreamnav/policy_quantization.py",
    "runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt",
    "data/flights-challenge/train/manifest.json", "data/mpc-train-challenge/train/manifest.json",
)
EPISODES = {"data/flights-challenge/train": 1326, "data/mpc-train-challenge/train": 1021}
MAX_MEMBERS = 50000
MAX_UNCOMPRESSED_BYTES = 3 * 1024 ** 3


class InstallError(Exception):
    pass


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(name):
    value = PurePosixPath(name)
    if (not value.parts or value.is_absolute() or ".." in value.parts
            or "\\" in name or ":" in value.parts[0]):
        raise InstallError("Unsafe archive or manifest path: {!r}".format(name))
    return value


def inside(path, root):
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def manifest(path):
    value = json.loads(path.read_text())
    if value.get("bundle_id") != BUNDLE_ID or value.get("schema_version") != 1:
        raise InstallError("The package manifest identifies a different release.")
    files = value.get("files")
    if not isinstance(files, dict) or not files:
        raise InstallError("The package manifest has no file-checksum table.")
    for name, item in files.items():
        relative_path(name)
        if (not isinstance(item, dict) or not isinstance(item.get("bytes"), int)
                or item["bytes"] < 0 or not isinstance(item.get("sha256"), str)
                or len(item["sha256"]) != 64):
            raise InstallError("Invalid file-checksum entry: " + name)
    return value


def verify_project(root):
    for name in REQUIRED:
        path = root.joinpath(*relative_path(name).parts)
        if not path.is_file() or path.is_symlink() or not inside(path, root):
            raise InstallError("Required project file is missing or unsafe: " + name)
    value = manifest(root / "bundle_manifest.json")
    files = value["files"]
    for name in REQUIRED:
        if name != "bundle_manifest.json" and name not in files:
            raise InstallError("Required file is absent from the checksum manifest: " + name)
    total = len(files)
    print("Verifying {:,} bundled files in {}...".format(total, root), flush=True)
    for index, (name, expected) in enumerate(files.items(), 1):
        path = root.joinpath(*relative_path(name).parts)
        if not path.is_file() or path.is_symlink() or not inside(path, root):
            raise InstallError("A bundled file is missing or unsafe: " + name)
        if path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
            raise InstallError("A bundled file differs from the verified package: " + name)
        if index % 250 == 0 or index == total:
            print("  Verified {:,}/{:,} files ({:.1f}%)".format(index, total, 100 * index / total), flush=True)
    for directory, expected in EPISODES.items():
        count = len(list((root / directory).glob("episode-*.npz")))
        if count != expected:
            raise InstallError("Expected {} recorded episodes in {}; found {}.".format(expected, directory, count))
    print("All bundled files and required training episode counts verified.", flush=True)
    return value


def ready(target, repeated=False):
    print("\nFILES READY: {}".format(target))
    print("The complete project, recorded flights, and trained prediction checkpoint are present.")
    if repeated:
        print("This same package is already installed. Its bundled files passed verification; existing results were preserved.")
        print("Check the current stage with:")
        print('bash "$HOME/DreamNav_Run/run.sh" status')
    else:
        print("The Python environment has not been created yet. The next command requests a CPU setup job:")
        print('bash "$HOME/DreamNav_Run/run.sh" submit-setup')
    print("This starter did not submit a job, allocate a GPU, or start training.")


def publish(source, destination):
    # Reserve the name using an exclusive mkdir. The existing installation
    # lock serializes starters, and mkdir refuses any pre-existing path.
    # Standard POSIX rename can replace this empty directory. Unlike
    # renameat2(RENAME_NOREPLACE), it is supported by ordinary NFS servers.
    print("Publishing verified project using standard directory rename...", flush=True)
    try:
        destination.mkdir(mode=0o700)
    except FileExistsError:
        raise InstallError("The destination already exists and was preserved: " + str(destination))
    reservation = destination.lstat()
    try:
        os.rename(source, destination)
    except OSError as error:
        # Only remove the empty reservation that we created. Never remove
        # a pre-existing project, a replacement directory, or its contents.
        try:
            current = destination.lstat()
            if ((current.st_dev, current.st_ino) == (reservation.st_dev, reservation.st_ino)
                    and stat.S_ISDIR(current.st_mode)):
                destination.rmdir()
        except OSError:
            pass
        raise InstallError("The extracted files passed verification, but the filesystem rejected the standard directory rename: {}. Destination: {}".format(error, destination)) from error
    print("Project folder created: {}".format(destination), flush=True)


def main():
    home = Path(sys.argv[1]).expanduser().resolve()
    expected_sha, size_text = sys.argv[2:4]
    if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha) or not size_text.isdigit():
        raise InstallError("This is an unfinished release template. Use the delivered start_dreamnav.sh file.")
    expected_size = int(size_text)
    target = home / ARCHIVE_ROOT
    print("Home folder in this session: {}".format(home))
    print("Project destination: {}".format(target))
    print("Checking the package identity and files. No environment activation is needed.", flush=True)
    with (home / ".dreamnav-install.lock").open("a") as lock:
        print("Acquiring installation lock...", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        print("Installation lock acquired.", flush=True)
        if target.exists() or target.is_symlink():
            proof = target / "workflow/upload.json"
            if target.is_symlink() or not target.is_dir() or not proof.is_file():
                raise InstallError("The destination already exists and is not an installation made by this starter. It was preserved: " + str(target))
            installed = json.loads(proof.read_text())
            if (installed.get("archive_sha256") != expected_sha
                    or installed.get("archive_bytes") != expected_size
                    or installed.get("manifest_sha256") != sha(target / "bundle_manifest.json")):
                raise InstallError("The destination belongs to another package or its manifest changed. It was preserved: " + str(target))
            verify_project(target)
            ready(target, repeated=True)
            return
        candidates = sorted(path for path in home.glob("DreamNav_Run*.zip") if path.is_file())
        matches = []
        for path in candidates:
            if path.stat().st_size == expected_size:
                print("Checking SHA-256 of {} ({:,} bytes)...".format(path.name, expected_size), flush=True)
                if sha(path) == expected_sha:
                    matches.append(path)
        if not matches:
            seen = ", ".join(path.name for path in candidates) or "none"
            raise InstallError("The matching DreamNav_Run ZIP is not in this session's home folder. "
                               "Upload the delivered ZIP through the file browser inside this CPU Jupyter session, "
                               "then run the starter again. Candidate filenames found: " + seen)
        archive = matches[0]
        print("Verified archive: {}".format(archive.name), flush=True)
        temporary = Path(tempfile.mkdtemp(prefix=".dreamnav-extract-", dir=str(home)))
        print("Extracting into temporary folder: {}".format(temporary), flush=True)
        try:
            with zipfile.ZipFile(archive) as handle:
                infos = handle.infolist()
                if len(infos) > MAX_MEMBERS or sum(info.file_size for info in infos) > MAX_UNCOMPRESSED_BYTES:
                    raise InstallError("The package exceeds the expected extraction limits.")
                names = set()
                file_names = set()
                for info in infos:
                    path = relative_path(info.filename)
                    if path.parts[0] != ARCHIVE_ROOT or len(path.parts) < 2 and not info.is_dir():
                        raise InstallError("Unexpected top-level archive path: " + info.filename)
                    if info.filename in names:
                        raise InstallError("Repeated archive member: " + info.filename)
                    names.add(info.filename)
                    if stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1:
                        raise InstallError("Symbolic links and encrypted members are not permitted: " + info.filename)
                    if not info.is_dir():
                        file_names.add(str(PurePosixPath(*path.parts[1:])))
                total_files = len(file_names)
                extracted = 0
                print("Extracting {:,} files...".format(total_files), flush=True)
                for info in infos:
                    relative = relative_path(info.filename)
                    destination = temporary.joinpath(*relative.parts)
                    if not inside(destination, temporary):
                        raise InstallError("Archive path escapes the staging directory: " + info.filename)
                    if info.is_dir():
                        destination.mkdir(parents=True, exist_ok=True)
                    else:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with handle.open(info) as source, destination.open("xb") as output:
                            shutil.copyfileobj(source, output, 1024 * 1024)
                        os.chmod(destination, 0o755 if destination.suffix == ".sh" else 0o644)
                        extracted += 1
                        if extracted % 250 == 0 or extracted == total_files:
                            print("  Extracted {:,}/{:,} files ({:.1f}%)".format(extracted, total_files, 100 * extracted / total_files), flush=True)
            print("Extraction finished. Checking extracted file contents...", flush=True)
            staged = temporary / ARCHIVE_ROOT
            value = verify_project(staged)
            if file_names != set(value["files"]) | {"bundle_manifest.json"}:
                raise InstallError("The ZIP file list and checksum manifest do not agree.")
            (staged / "workflow").mkdir(exist_ok=True)
            proof = {"schema_version": 1, "bundle_id": BUNDLE_ID, "bundled_data": True,
                     "project_root": str(target), "archive": str(archive),
                     "archive_sha256": expected_sha, "archive_bytes": expected_size,
                     "manifest_sha256": sha(staged / "bundle_manifest.json"),
                     "training_episode_counts": EPISODES}
            (staged / "workflow/upload.json").write_text(json.dumps(proof, indent=2) + "\n")
            publish(staged, target)
        finally:
            shutil.rmtree(temporary)
        ready(target)


try:
    main()
except (InstallError, OSError, ValueError, zipfile.BadZipFile, KeyError) as error:
    print("\nFILES NOT INSTALLED: {}".format(error), file=sys.stderr)
    raise SystemExit(2)
DREAMNAV_INSTALLER_PYTHON
