#!/usr/bin/env python3
"""Collect existing DreamNav evidence without running or modifying experiments.

Python 3.8+ standard library only. Run from any directory in the same HPC
account and storage environment that contains ~/DreamNav_Run.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

STUDY = Path('runs/bptt-consistency/full')
RESULT_ROOTS = (STUDY, Path('runs/policy-ptq-qat/full'),
                Path('runs/policy-quantization/full'))
SOURCE_ROOTS = ('dreamnav', 'scripts', 'setup', 'tests')
SOURCE_SUFFIXES = {'.py', '.sh', '.json', '.toml', '.txt', '.md', '.yaml', '.yml'}
SKIP_DIRS = {'.venv', '.build', '.git', '__pycache__', '.pytest_cache', 'node_modules'}
BLOCK = 1024 * 1024


def say(message):
    print(message, flush=True)


def signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def is_temporary(name):
    return (name.startswith('.') or '.writing-' in name or '.tmp.' in name
            or name.endswith(('.tmp', '.temp', '.lock', '.writing')))


def gather(root, start, warnings, source_only=False):
    """Walk only declared subtrees; never follow symbolic links."""
    start = root / start
    if start.is_symlink():
        warnings.append({'path': str(start), 'reason': 'symbolic link skipped'})
        return
    if not start.exists():
        return
    if start.is_file():
        yield start
        return
    def walk_error(error):
        warnings.append({'path': str(error.filename), 'reason': str(error)})
    for directory, dirs, files in os.walk(str(start), followlinks=False, onerror=walk_error):
        current = Path(directory)
        allowed = []
        for name in sorted(dirs):
            path = current / name
            if (name in SKIP_DIRS or is_temporary(name)
                    or path.relative_to(root) == Path('workflow/cache')):
                continue
            if path.is_symlink():
                warnings.append({'path': str(path), 'reason': 'symbolic link skipped'})
                continue
            allowed.append(name)
        dirs[:] = allowed
        for name in sorted(files):
            path = current / name
            if is_temporary(name):
                continue
            if source_only and path.suffix.lower() not in SOURCE_SUFFIXES:
                continue
            try:
                info = path.lstat()
            except OSError as error:
                warnings.append({'path': str(path), 'reason': str(error)})
                continue
            if not stat.S_ISREG(info.st_mode):
                warnings.append({'path': str(path), 'reason': 'not a regular file; skipped'})
                continue
            yield path


def inventory(project):
    files = {}
    warnings = []
    def add(root, path, prefix, source_only=False):
        for file in gather(root, Path(path), warnings, source_only):
            files[prefix + file.relative_to(root).as_posix()] = file
    for path in RESULT_ROOTS + (Path('workflow'), Path('logs/setup')):
        add(project, path, 'DreamNav_Run/')
    for path in SOURCE_ROOTS:
        add(project, path, 'DreamNav_Run/', True)
    for path in ('run.sh', 'pyproject.toml', 'bundle_manifest.json', 'README.md',
                 'START_HERE.md', 'RESULTS.md', 'data/planned-ranges.json',
                 'data/flights-challenge/train/manifest.json',
                 'data/mpc-train-challenge/train/manifest.json',
                 'runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt'):
        add(project, path, 'DreamNav_Run/')
    # Include protocol notes, but not historical smoke-test result directories.
    for path in sorted((project / 'contribution').glob('*.md')):
        add(project, path.relative_to(project), 'DreamNav_Run/')
    # Capture the exact additive completion-pack source, when it is present.
    control = project / 'workflow/finish-parallel/control.json'
    if control.is_file():
        try:
            pack = Path(json.loads(control.read_text())['pack_root']).resolve()
            allowed = (project.parent / 'DreamNav_ParallelPack' / 'releases').resolve()
            pack.relative_to(allowed)
            if pack.is_dir():
                add(pack, '.', 'finish_pack/', True)
            else:
                warnings.append({'path': str(pack), 'reason': 'recorded pack unavailable'})
        except (OSError, KeyError, TypeError, ValueError) as error:
            warnings.append({'path': str(control), 'reason': 'could not locate exact pack: ' + str(error)})
    return sorted(files.items()), warnings


def read_status(project):
    # Status is a read-only operation. Its failure must not prevent collection.
    helper = project.parent / 'dreamnav_parallel.sh'
    command = ['bash', str(helper), 'status'] if helper.is_file() else [
        'bash', str(project / 'run.sh'), 'status']
    try:
        p = subprocess.run(command, cwd=str(project), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=25)
        return 'Command exit code: {}\n{}'.format(p.returncode, p.stdout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return 'Live status unavailable: {}\nSaved workflow records are included.\n'.format(error)


def collect_member(archive, name, path):
    """Capture a bounded snapshot and check if the source changed while copied."""
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise OSError('Not a regular file: ' + str(path))
    digest = hashlib.sha256()
    copied = 0
    with os.fdopen(os.open(str(path), os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)), 'rb') as source:
        opened = os.fstat(source.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise OSError('Not a regular file: ' + str(path))
        entry = zipfile.ZipInfo.from_file(str(path), arcname=name, strict_timestamps=False)
        # NPZ and image files are already compressed. Recompressing them wastes time.
        entry.compress_type = (zipfile.ZIP_STORED if path.suffix.lower() in
                               {'.npz', '.png', '.jpg', '.jpeg', '.zip', '.mp4', '.gz'}
                               else zipfile.ZIP_DEFLATED)
        entry._compresslevel = 3
        with archive.open(entry, 'w', force_zip64=True) as target:
            remaining = opened.st_size
            while remaining:
                block = source.read(min(BLOCK, remaining))
                if not block:
                    raise OSError('File ended while being copied: ' + str(path))
                target.write(block)
                digest.update(block)
                copied += len(block)
                remaining -= len(block)
        after_open = os.fstat(source.fileno())
    try:
        stable = (signature(before) == signature(opened) == signature(after_open)
                  == signature(path.lstat()) and copied == before.st_size)
    except OSError:
        stable = False
    return {'path': name, 'bytes': copied, 'sha256': digest.hexdigest(), 'stable': stable}


def unique_output(path):
    if not path.exists() and not path.is_symlink():
        return path
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    return path.with_name(path.stem + '-' + stamp + path.suffix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.home() / 'DreamNav_Run')
    parser.add_argument('--output', type=Path, default=Path.home() / 'DreamNav_recovered_results.zip')
    parser.add_argument('--no-status', action='store_true', help='Skip the optional read-only scheduler status query.')
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    if not (project / STUDY).is_dir():
        raise RuntimeError('Missing study directory: {}. Open the same HPC service/account used for training.'.format(project / STUDY))
    destination = unique_output(args.output.expanduser().absolute())
    if not destination.parent.is_dir():
        raise RuntimeError('Output directory does not exist: ' + str(destination.parent))
    if project == destination.resolve() or project in destination.resolve().parents:
        raise RuntimeError('Write the archive outside the project directory.')
    say('Project: ' + str(project))
    say('Finding existing training and evaluation files (no experiments will run)...')
    files, warnings = inventory(project)
    prefix = 'DreamNav_Run/' + STUDY.as_posix() + '/'
    study_count = sum(name.startswith(prefix) for name, _ in files)
    if not study_count:
        raise RuntimeError('Study directory contains no collectable files. No archive created.')
    sizes = {}
    for name, path in files:
        sizes[name] = path.stat().st_size
    total = sum(sizes.values())
    free = shutil.disk_usage(str(destination.parent)).free
    say('Found {:,} files ({:,} in the training study), {:.1f} MiB before compression.'.format(
        len(files), study_count, total / 1024**2))
    if free < total:
        say('WARNING: free disk space is below the uncompressed size. Compression may help; a quota or disk error will stop collection safely.')
    # An optional status snapshot helps distinguish recorded completion from outcomes.
    status = 'Status query skipped. Saved workflow records are included.\n' if args.no_status else read_status(project)
    summary_names = ('REPORT.md', 'results.json', 'development_results.json',
                     'confirmation_results.json', 'development_curves.csv',
                     'confirmation_table.csv', 'frozen_study.json')
    found = {name: (prefix + name in sizes) for name in summary_names}
    say('Report and summary files found: {}/{} (raw evaluation files are collected regardless).'.format(sum(found.values()), len(found)))
    entries = []
    fd, temporary_name = tempfile.mkstemp(prefix='.dreamnav-collection-', suffix='.zip.tmp', dir=str(destination.parent))
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        say('Creating archive: ' + str(destination))
        with zipfile.ZipFile(str(temporary), 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=3, allowZip64=True) as archive:
            written = 0
            for i, (name, path) in enumerate(files, 1):
                item = collect_member(archive, name, path)
                entries.append(item)
                written += item['bytes']
                if not item['stable']:
                    warnings.append({'path': name, 'reason': 'file changed during collection; snapshot may be incomplete'})
                if i == 1 or i % 100 == 0 or i == len(files):
                    say('  Archived {:,}/{:,} files ({:.1f}/{:.1f} MiB read)'.format(i, len(files), written/1024**2, total/1024**2))
            manifest = {
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'collection_type': 'manual snapshot of existing results, not a scientific completion certificate',
                'project': str(project), 'study_file_count': study_count,
                'file_count': len(entries), 'study_summary_files_present': found,
                'warnings': warnings, 'files': entries,
                'excluded': ['raw training recordings and unrelated historical runs',
                             'workflow/cache', 'Python environment and build caches',
                             'temporary files and symbolic links'],
            }
            archive.writestr('collection_manifest.json', json.dumps(manifest, indent=2) + '\n')
            archive.writestr('hpc_status.txt', status)
            archive.writestr('README.txt',
                'DreamNav manual results snapshot\n\n'
                'No experiments were submitted, resumed, or modified by the collector.\n'
                'Start with DreamNav_Run/runs/bptt-consistency/full/.\n'
                'Raw evaluations and training checkpoints are retained even if summaries are absent.\n'
                'Any existing quantization outputs are included separately; their presence does not prove completion.\n'
                'See collection_manifest.json for captured files, checksums, warnings and missing summaries.\n'
                'See hpc_status.txt and DreamNav_Run/workflow/ for recorded progress.\n')
        say('Verifying ZIP integrity (reading back every member)...')
        with zipfile.ZipFile(str(temporary), 'r') as archive:
            bad = archive.testzip()
            if bad is not None:
                raise RuntimeError('ZIP CRC verification failed for: ' + bad)
            if len(archive.namelist()) != len(entries) + 3:
                raise RuntimeError('Unexpected archive member count.')
        # Standard rename/replace: no unsupported renameat2 flags on shared storage.
        # Pick a new destination if another archive appeared during collection.
        destination = unique_output(destination)
        os.replace(str(temporary), str(destination))
        say('\nCOLLECTION COMPLETE: ' + str(destination))
        say('Archive size: {:.1f} MiB. ZIP integrity verified.'.format(destination.stat().st_size / 1024**2))
        if warnings:
            say('WARNING: {} collection warning(s); see collection_manifest.json in the ZIP.'.format(len(warnings)))
        say('Download this archive through the Jupyter file browser and upload it to ChatGPT.')
        return 0
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say('\nCOLLECTION INTERRUPTED. Existing experiment results were not modified.')
        sys.exit(130)
    except Exception as error:
        print('COLLECTION STOPPED: ' + str(error), file=sys.stderr, flush=True)
        sys.exit(1)
