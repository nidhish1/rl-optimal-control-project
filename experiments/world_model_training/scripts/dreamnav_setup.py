#!/usr/bin/env python3
"""Find the DreamNav files and run setup from the correct folder.

This helper uses only Python's standard library. It works from your home
directory. It never submits a job or starts a training experiment.

Examples, after uploading this file to your home directory:
  python "$HOME/dreamnav_setup.py" locate
  python "$HOME/dreamnav_setup.py" install
  python "$HOME/dreamnav_setup.py" attach
  python "$HOME/dreamnav_setup.py" check

If files are outside the usual locations, add --search-root /their/parent.
Use --project, --archive or --dataset to select an exact path when needed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import getpass
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile


PROJECT_FILES = (
    "pyproject.toml",
    "dreamnav/model.py",
    "dreamnav/bptt_study.py",
    "scripts/attach_dreamnav_data.py",
)
PRUNE = {
    ".venv", "venv", "env", ".git", ".cache", ".conda", "node_modules",
    "site-packages", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
    ".npm", ".rustup", ".cargo",
}
MAX_ARCHIVE_BYTES = 2 * 1024 ** 3
MAX_ARCHIVE_MEMBERS = 30_000


class SetupError(Exception):
    """A concrete setup problem that can be printed without a Python traceback."""


@dataclass(frozen=True)
class ProjectArchive:
    path: Path
    prefix: PurePosixPath


def is_project(path):
    path = Path(path)
    return all((path / name).is_file() for name in PROJECT_FILES)


def search_roots(extra=(), home=None, cwd=None, script=None):
    """Search user locations, never the whole filesystem by default."""
    home = Path.home() if home is None else Path(home)
    cwd = Path.cwd() if cwd is None else Path(cwd)
    script = Path(__file__).resolve().parent if script is None else Path(script)
    user = getpass.getuser()
    candidates = [cwd, script, home, Path("/scratch") / user, *map(Path, extra)]
    roots = []
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate == Path(candidate.anchor) or not candidate.is_dir() or candidate in roots:
            continue
        roots.append(candidate)
    return roots


def walk_locations(roots, max_depth=6):
    seen = {}
    for root in roots:
        root = Path(root).resolve()
        for directory, subdirs, filenames in os.walk(root, followlinks=False):
            directory = Path(directory)
            resolved = directory.resolve()
            depth = len(directory.relative_to(root).parts)
            remaining_depth = max_depth - depth
            if seen.get(resolved, -1) >= remaining_depth:
                subdirs[:] = []
                continue
            seen[resolved] = remaining_depth
            subdirs[:] = sorted(name for name in subdirs
                                if name not in PRUNE and not (directory / name).is_symlink())
            if depth >= max_depth:
                subdirs[:] = []
            yield directory, filenames


def _safe_zip_path(info):
    path = PurePosixPath(info.filename)
    if (path.is_absolute() or ".." in path.parts or "\\" in info.filename
            or (path.parts and ":" in path.parts[0])):
        raise SetupError(f"Unsafe archive entry: {info.filename!r}")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise SetupError(f"The project ZIP contains a symbolic link: {info.filename!r}")
    return path


def inspect_archive(path):
    path = Path(path).expanduser().resolve()
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len(members) > MAX_ARCHIVE_MEMBERS or sum(item.file_size for item in members) > MAX_ARCHIVE_BYTES:
                raise SetupError(f"Project ZIP exceeds the helper's extraction limits: {path}")
            names = set()
            for item in members:
                name = _safe_zip_path(item)
                if not item.is_dir():
                    if name in names:
                        raise SetupError(f"Project ZIP has a repeated file path: {name}")
                    names.add(name)
            prefixes = []
            for name in names:
                if name.name != "pyproject.toml":
                    continue
                prefix = name.parent
                if all(prefix / file in names for file in PROJECT_FILES):
                    prefixes.append(prefix)
            if len(prefixes) != 1:
                raise SetupError(f"Expected one DreamNav contribution project inside {path}; found {len(prefixes)}.")
            return ProjectArchive(path, prefixes[0])
    except (OSError, zipfile.BadZipFile) as error:
        raise SetupError(f"Cannot read project ZIP {path}: {error}") from error


def discover(roots, max_depth=6):
    projects, archives, datasets = [], [], []
    for directory, filenames in walk_locations(roots, max_depth):
        if "pyproject.toml" in filenames and is_project(directory):
            projects.append(directory.resolve())
        for filename in filenames:
            lowered = filename.lower()
            path = directory / filename
            if "dreamnav" in lowered and lowered.endswith(".zip"):
                try:
                    archives.append(inspect_archive(path))
                except SetupError:
                    # Other DreamNav ZIPs may be original snapshots or old calibration work.
                    continue
            if lowered.startswith("dreamnav-datasets") and lowered.endswith((".tar", ".tar.gz", ".tgz", ".tar.xz", ".tar.bz2")):
                datasets.append(path.resolve())
    return (sorted(set(projects)),
            sorted(set(archives), key=lambda item: str(item.path)),
            sorted(set(datasets)))


def _unique(items, description, flag):
    if not items:
        raise SetupError(f"No {description} was found in the searched locations. "
                         f"Upload it to your Cloud Bursting files, or supply its exact path with {flag}.")
    if len(items) > 1:
        paths = [str(item.path if isinstance(item, ProjectArchive) else item) for item in items]
        raise SetupError(f"More than one {description} was found. No file was chosen or changed.\n"
                         + "\n".join("  " + value for value in paths)
                         + f"\nUse {flag} followed by one exact path from that list, inside straight quotes.")
    return items[0]


def extract_project(archive, destination=None):
    """Extract into a new directory, then rename it into place; never overwrite."""
    if not isinstance(archive, ProjectArchive):
        archive = inspect_archive(archive)
    default_name = archive.prefix.name or archive.path.stem
    destination = (archive.path.parent / default_name if destination is None
                   else Path(destination).expanduser()).resolve()
    if destination.exists():
        raise SetupError(f"Extraction destination already exists: {destination}\n"
                         "It was not changed. Use --project to use that extracted folder, "
                         "or --destination to extract into a different new folder.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="dreamnav-unpack-", dir=destination.parent))
    try:
        with zipfile.ZipFile(archive.path) as handle:
            for item in handle.infolist():
                name = _safe_zip_path(item)
                try:
                    relative = name.relative_to(archive.prefix)
                except ValueError:
                    continue
                if str(relative) == ".":
                    continue
                target = staging.joinpath(*relative.parts)
                if item.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with handle.open(item) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
        if not is_project(staging):
            raise SetupError("Extracted archive is missing the required DreamNav project files.")
        # os.rename does not merge directories. The pre-existing destination check is explicit.
        if destination.exists():
            raise SetupError(f"Destination appeared during extraction and was preserved: {destination}")
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"Extracted project: {destination}", flush=True)
    return destination


def resolve_project(projects, archives, project=None, archive=None, destination=None, extract=False):
    if project and archive:
        raise SetupError("Use either --project for an extracted folder or --archive for a ZIP, not both.")
    if project:
        selected = Path(project).expanduser().resolve()
        if not is_project(selected):
            raise SetupError(f"This is not the extracted contribution project folder: {selected}\n"
                             "That folder must directly contain pyproject.toml, dreamnav/ and scripts/.")
        return selected
    if archive:
        selected_archive = inspect_archive(archive)
    elif projects:
        return _unique(projects, "extracted contribution project", "--project")
    else:
        selected_archive = _unique(archives, "DreamNav contribution ZIP", "--archive")
    if not extract:
        return selected_archive
    return extract_project(selected_archive, destination)


def resolve_dataset(datasets, dataset=None):
    selected = Path(dataset).expanduser().resolve() if dataset else _unique(datasets, "dataset TAR", "--dataset")
    if not selected.is_file():
        raise SetupError(f"The dataset archive does not exist: {selected}")
    try:
        with tarfile.open(selected) as handle:
            has_episode = any(item.isfile() and item.name.startswith("data/")
                              and item.name.endswith(".npz") for item in handle)
        if not has_episode:
            raise SetupError(f"No data/.../*.npz flight episodes were found inside {selected}")
    except (OSError, tarfile.TarError) as error:
        raise SetupError(f"Cannot read dataset TAR {selected}: {error}") from error
    return selected


def choose_python(project, explicit=None, create=False):
    if explicit:
        selected = shutil.which(explicit) or str(Path(explicit).expanduser().resolve())
        if not Path(selected).is_file():
            raise SetupError(f"Python interpreter was not found: {explicit}")
        return Path(selected)
    project_python = Path(project) / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if project_python.is_file():
        return project_python
    if sys.prefix != sys.base_prefix:
        # Reuse the user's already-activated environment, as in the screenshot.
        return Path(sys.executable)
    if not create:
        return Path(sys.executable)
    print(f"Creating a Python environment in {Path(project) / '.venv'}", flush=True)
    venv.EnvBuilder(with_pip=True).create(Path(project) / ".venv")
    return project_python


def run_command(command, project):
    print(f"Project folder: {project}", flush=True)
    print("Running: " + shlex.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), cwd=str(project), check=True)


def install(project, python):
    version = subprocess.run([str(python), "-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"],
                             cwd=str(project), check=True, text=True, capture_output=True).stdout.strip()
    if version not in {"3.12", "3.13"}:
        raise SetupError(f"The project's required Python version is 3.12 or 3.13; this interpreter is {version}: {python}")
    print("Installing the project and its dependencies. This does not start training.", flush=True)
    run_command([python, "-m", "pip", "install", "-e", ".[dev]"], project)
    print("Installation completed. The next setup action is attach.", flush=True)


def attach(project, python, dataset):
    script = (Path(project) / "scripts/attach_dreamnav_data.py").resolve()
    print(f"Dataset archive: {dataset}", flush=True)
    print("Copying the recorded flight episodes into the project. This does not train a model.", flush=True)
    run_command([python, script, dataset, "--root", project], project)
    print("Dataset attachment completed. The existing course-range ledger was preserved by the attachment script.", flush=True)


def check(project, python):
    print("Running the small arithmetic check. This does not submit a job or train a drone.", flush=True)
    run_command([python, "-m", "dreamnav.bptt_study", "check"], project)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("locate", "install", "attach", "check"), nargs="?", default="locate")
    parser.add_argument("--project", type=Path, help="Exact extracted project folder containing pyproject.toml")
    parser.add_argument("--archive", type=Path, help="Exact contribution ZIP; install/attach/check extract into a new folder")
    parser.add_argument("--dataset", type=Path, help="Exact dataset TAR, including its actual filename")
    parser.add_argument("--destination", type=Path, help="New extraction folder; existing folders are never overwritten")
    parser.add_argument("--search-root", action="append", default=[], type=Path, help="Additional parent folder to search")
    parser.add_argument("--max-depth", type=int, default=6, help="Maximum discovery depth under each search root (default: 6)")
    parser.add_argument("--python", help="Optional exact Python executable to use")
    args = parser.parse_args(argv)
    if not 1 <= args.max_depth <= 12:
        parser.error("--max-depth must be between 1 and 12")
    try:
        roots = search_roots(args.search_root)
        print(f"Your current folder: {Path.cwd()}")
        print(f"Python running this helper: {sys.executable}")
        print("Searching: " + ", ".join(map(str, roots)), flush=True)
        projects, archives, datasets = discover(roots, args.max_depth)
        if args.action == "locate":
            if args.project:
                selected = resolve_project([], [], project=args.project)
                projects = sorted(set(projects + [selected]))
            if args.archive:
                selected_archive = inspect_archive(args.archive)
                archives = sorted(set(archives + [selected_archive]), key=lambda item: str(item.path))
            if args.dataset:
                datasets = sorted(set(datasets + [resolve_dataset([], args.dataset)]))
            print("\nExtracted project folders:")
            print("\n".join("  " + str(p) for p in projects) or "  None found")
            print("Project ZIP files:")
            print("\n".join("  " + str(p.path) for p in archives) or "  None found")
            print("Dataset TAR files:")
            print("\n".join("  " + str(p) for p in datasets) or "  None found")
            print("\nNo files were changed and no experiment was started.")
            print("Use the install action to install dependencies from the detected project folder.")
            return 0
        selected = resolve_project(projects, archives, args.project, args.archive, args.destination, extract=True)
        python = choose_python(selected, args.python, create=(args.action == "install"))
        if args.action == "install":
            install(selected, python)
        elif args.action == "attach":
            attach(selected, python, resolve_dataset(datasets, args.dataset))
        else:
            check(selected, python)
        print("No training experiment or scheduler job was started.")
        return 0
    except SetupError as error:
        print(f"\nSETUP STOPPED: {error}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as error:
        print("\nThe command printed above failed. Read its error immediately above this line. "
              "No training experiment or scheduler job was started.", file=sys.stderr)
        return error.returncode or 1
    except (OSError, zipfile.BadZipFile, tarfile.TarError) as error:
        print(f"\nSETUP STOPPED: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
