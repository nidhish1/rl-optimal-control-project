"""Create a verified, explicitly complete-or-partial DreamNav analysis archive.

Only declared project/result directories are considered.  This module never
walks the user's home folder, the Python environment, or the training datasets.
It uses standard rename/replace operations, including on shared filesystems.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import uuid
import zipfile


SCHEMA_VERSION = 1
FULL = Path("runs/bptt-consistency/full")
QUANT = Path("runs/policy-ptq-qat/full")
ORIGINAL_QUANT = Path("runs/policy-quantization/full")
EXCLUDED_COMPONENTS = {".venv", ".build", "__pycache__", ".git", ".pytest_cache", "node_modules"}
EXCLUDED_DESCRIPTION = [
    "Python environments and build/download caches",
    "Raw recorded-flight datasets (their manifests and training identities are retained)",
    "Prepared training-window cache (workflow/cache)",
    "Unrelated home-directory files and unrelated historical experiments",
    "Symbolic links, special files, unfinished temporary writes, and the collecting job's live log",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Refusing to replace a symbolic link: " + str(path))
    temporary = path.with_name(path.name + ".writing-" + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _temporary_name(name):
    return (name.startswith(".") or ".writing-" in name or ".tmp." in name
            or name.endswith((".tmp", ".temp", ".lock", ".writing"))
            or name.startswith((".nfs", ".auto-queue", ".finish-", "core.")))


def _regular_files(root, start, omitted, excluded_paths):
    """Yield lexically confined regular files, without following directory links."""
    root, start = Path(root), Path(start)
    if not start.exists() and not start.is_symlink():
        return
    if start.is_symlink():
        omitted.append({"path": str(start.relative_to(root)), "reason": "symbolic link"})
        return
    if start.is_file():
        candidates = [start]
    else:
        candidates = []
        for directory, dirs, names in os.walk(str(start), followlinks=False):
            current = Path(directory)
            kept = []
            for name in sorted(dirs):
                child = current / name
                relative = child.relative_to(root)
                if (name in EXCLUDED_COMPONENTS or relative == Path("workflow/cache")
                        or _temporary_name(name)):
                    continue
                if child.is_symlink():
                    omitted.append({"path": str(relative), "reason": "symbolic link"})
                else:
                    kept.append(name)
            dirs[:] = kept
            candidates.extend(current / name for name in sorted(names))
    for path in candidates:
        relative = path.relative_to(root)
        if path in excluded_paths or any(part in EXCLUDED_COMPONENTS for part in relative.parts):
            continue
        if _temporary_name(path.name):
            continue
        try:
            info = path.lstat()
        except OSError as error:
            omitted.append({"path": str(relative), "reason": str(error)})
            continue
        if not stat.S_ISREG(info.st_mode):
            omitted.append({"path": str(relative), "reason": "symbolic link or special file"})
            continue
        yield path


def inventory(project, pack_root=None, exclude_paths=()):
    """Return (archive-name, local-path) pairs and explicit exceptional omissions."""
    project = Path(project).resolve()
    excluded = {Path(p).absolute() for p in exclude_paths}
    omitted, files = [], {}
    roots = [project / FULL, project / QUANT, project / ORIGINAL_QUANT, project / "workflow", project / "logs/setup"]
    for start in roots:
        for path in _regular_files(project, start, omitted, excluded):
            files["DreamNav_Run/" + path.relative_to(project).as_posix()] = path
    for name in ("run.sh", "pyproject.toml", "bundle_manifest.json", "README.md", "START_HERE.md",
                 "data/planned-ranges.json", "data/flights-challenge/train/manifest.json",
                 "data/mpc-train-challenge/train/manifest.json",
                 "runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt"):
        for path in _regular_files(project, project / name, omitted, excluded):
            files["DreamNav_Run/" + path.relative_to(project).as_posix()] = path
    for name in ("dreamnav", "scripts", "setup", "tests"):
        for path in _regular_files(project, project / name, omitted, excluded):
            if path.suffix in {".py", ".sh", ".json", ".toml", ".txt", ".md", ".yaml", ".yml"}:
                files["DreamNav_Run/" + path.relative_to(project).as_posix()] = path
    contribution = project / "contribution"
    if contribution.is_dir() and not contribution.is_symlink():
        for path in sorted(contribution.glob("*.md")):
            if path.is_file() and not path.is_symlink():
                files["DreamNav_Run/" + path.relative_to(project).as_posix()] = path
    if pack_root:
        pack_root = Path(pack_root).resolve()
        for path in _regular_files(pack_root, pack_root, omitted, excluded):
            if path.suffix in {".py", ".sh", ".md", ".json", ".txt", ".toml", ".log", ".xml"}:
                files["finish_pack/" + path.relative_to(pack_root).as_posix()] = path
    return sorted(files.items()), omitted


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _copy_member(archive, name, path):
    """Hash exactly the bytes stored, and report replacement/appending races."""
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("File became a link or special file: " + str(path))
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    digest, count, read_error = hashlib.sha256(), 0, None
    with os.fdopen(fd, "rb") as source:
        opened = os.fstat(source.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("Opened file is no longer regular: " + str(path))
        with archive.open(name, "w", force_zip64=True) as target:
            # Bound the snapshot to the size at open, so a live log cannot grow
            # faster than the reader and prevent an archive from completing.
            remaining = opened.st_size
            while remaining:
                try:
                    block = source.read(min(1024 * 1024, remaining))
                except OSError as error:
                    read_error = str(error)
                    break
                if not block:
                    break
                target.write(block)
                digest.update(block)
                count += len(block)
                remaining -= len(block)
        after_open = os.fstat(source.fileno())
    try:
        after_path = path.lstat()
        consistent = (read_error is None and _signature(before) == _signature(opened) == _signature(after_open)
                      == _signature(after_path) and count == before.st_size)
    except OSError:
        consistent = False
    result = {"path": name, "bytes": count, "sha256": digest.hexdigest(), "stable_during_copy": consistent}
    if read_error:
        result["read_error"] = read_error
    return result


def _encoded_json(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _readme(status):
    headline = "COMPLETE EXPERIMENT" if status["complete"] else "PARTIAL RESULTS / DIAGNOSTICS"
    return ("# DreamNav data archive — " + headline + "\n\n"
            "Read `status.json` first. It records whether every required experiment completed.\n"
            "A file named data.zip is not by itself proof of experimental success.\n\n"
            "## Files to analyze\n\n"
            "- `DreamNav_Run/runs/bptt-consistency/full/`: four corrected-math study arms, "
            "three seeds, training histories/checkpoints, development/final evaluations and reports.\n"
            "- `DreamNav_Run/runs/policy-ptq-qat/full/`: separate FP32, static PTQ and QAT INT8 "
            "policies, costs, paired flights, timings, raw records and report.\n"
            "- `DreamNav_Run/runs/policy-quantization/full/`, if present: the earlier dynamic "
            "INT8 experiment. It is supplemental and is not static PTQ or QAT evidence.\n"
            "- `DreamNav_Run/workflow/`: queue receipts, job logs, stage records, audits and recovery records.\n"
            "- `finish_pack/`: the exact additive automation/quantization source used.\n"
            "- `manifest.json`: byte count and SHA-256 for every captured source/result file.\n"
            "- `scheduler.json`: the last available scheduler snapshot.\n\n"
            "Raw training recordings, virtual environments and build/cache directories are intentionally "
            "excluded; dataset manifests and per-run byte identities are retained.\n\n"
            "Matched-course differences should be paired by course and retain between-seed variation. "
            "Synthetic self-tests do not establish flight performance. Review all failed and timeout "
            "episodes; a smaller model is not automatically a faster or successful controller.\n\n"
            "Archive reason: " + status.get("reason", "") + "\n")


def collect_archive(project, destination=None, *, complete=False, reason="Manual snapshot",
                    missing_stages=(), scheduler_snapshot=None, pack_root=None, exclude_paths=(),
                    stage_statuses=None, receipt_path=None):
    """Write an analysis ZIP atomically, returning its path, identity and status.

    Missing/changing files make `status.json.complete` false even if the caller
    requested a successful final archive.  An existing unrecognized data.zip is
    retained as a timestamped backup.  A corrupt new ZIP is never published.
    """
    project = Path(project).resolve()
    if not project.is_dir():
        raise ValueError("Project directory is missing: " + str(project))
    destination = Path(destination or (project.parent / "data.zip")).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError("Refusing to replace a symbolic-link archive: " + str(destination))
    receipt_path = Path(receipt_path) if receipt_path is not None else project / "workflow/finish/archive.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.parent / ".dreamnav-data-archive.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        files, omitted = inventory(project, pack_root, exclude_paths)
        status_value = {
            "schema_version": SCHEMA_VERSION, "created_utc": utc_now(), "project_root": str(project),
            "complete": bool(complete), "reason": str(reason), "missing_stages": list(missing_stages),
            "stage_statuses": stage_statuses or {}, "warnings": [], "intentional_exclusions": EXCLUDED_DESCRIPTION,
            "meaning": "Scientific completion requires all corrected-math runs/evaluations and separate static PTQ/QAT results.",
        }
        if missing_stages:
            status_value["complete"] = False
        fd, temporary_name = tempfile.mkstemp(prefix="data.zip.writing-", dir=str(destination.parent))
        os.close(fd)
        temporary = Path(temporary_name)
        entries, failures = [], []
        try:
            with zipfile.ZipFile(str(temporary), "w", compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=5, allowZip64=True) as archive:
                for name, path in files:
                    try:
                        entries.append(_copy_member(archive, name, path))
                    except (OSError, ValueError) as error:
                        failures.append({"path": name, "reason": str(error)})
                unstable = [entry["path"] for entry in entries if not entry["stable_during_copy"]]
                if omitted or failures or unstable:
                    status_value["complete"] = False
                    status_value["warnings"] = [
                        {"kind": "exceptional_omissions", "items": omitted},
                        {"kind": "unreadable_files", "items": failures},
                        {"kind": "changed_during_copy", "paths": unstable},
                    ]
                status_value["outcome"] = "complete" if status_value["complete"] else "partial"
                manifest = {"schema_version": SCHEMA_VERSION, "created_utc": status_value["created_utc"],
                            "files": entries, "file_count": len(entries),
                            "uncompressed_bytes": sum(entry["bytes"] for entry in entries),
                            "exceptional_omissions": omitted + failures,
                            "intentional_exclusions": EXCLUDED_DESCRIPTION,
                            "snapshot_stable": not (omitted or failures or unstable)}
                archive.writestr("status.json", _encoded_json(status_value))
                archive.writestr("manifest.json", _encoded_json(manifest))
                archive.writestr("scheduler.json", _encoded_json(scheduler_snapshot or {}))
                archive.writestr("README.md", _readme(status_value).encode("utf-8"))
            with zipfile.ZipFile(str(temporary), "r") as check:
                bad = check.testzip()
                if bad is not None:
                    raise ValueError("New archive failed its CRC check: " + bad)
            digest = file_sha256(temporary)
            backup = None
            if destination.exists():
                try:
                    previous = read_json(receipt_path, {})
                except (ValueError, OSError):
                    previous = {}
                recognized = (previous.get("path") == str(destination)
                              and previous.get("sha256") == file_sha256(destination)
                              and previous.get("project_root") == str(project))
                if not recognized or (previous.get("complete") and not status_value["complete"]):
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                    backup = destination.with_name("data.before-dreamnav-" + stamp + "-" + uuid.uuid4().hex[:8] + ".zip")
                    os.rename(str(destination), str(backup))
            os.replace(str(temporary), str(destination))
            receipt = {"schema_version": SCHEMA_VERSION, "path": str(destination), "project_root": str(project),
                       "sha256": digest, "bytes": destination.stat().st_size, "created_utc": utc_now(),
                       "complete": status_value["complete"], "outcome": status_value["outcome"],
                       "file_count": len(entries), "crc_verified": True,
                       "preserved_existing_archive": str(backup) if backup else None}
            atomic_json(receipt_path, receipt)
            checksum = destination.with_name(destination.name + ".sha256")
            if checksum.is_symlink():
                raise ValueError("Archive saved, but checksum destination is a symbolic link: " + str(checksum))
            checksum_tmp = checksum.with_name(checksum.name + ".writing-" + uuid.uuid4().hex)
            checksum_tmp.write_text(digest + "  " + destination.name + "\n")
            os.replace(str(checksum_tmp), str(checksum))
            return receipt
        finally:
            if temporary.exists():
                temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.home() / "DreamNav_Run")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reason", default="Manual diagnostic snapshot; completion was not asserted")
    args = parser.parse_args(argv)
    receipt = collect_archive(args.project, args.output, reason=args.reason, pack_root=Path(__file__).resolve().parents[1])
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
