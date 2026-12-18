#!/usr/bin/env python3
"""Install this additive pack into an immutable home-directory release.

The generated paste block embeds the complete ZIP bytes and their SHA-256.
No download, login, upload, external package installation, or shell edit is
needed in the HPC terminal. This installer never writes to DreamNav_Run.
"""
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile


def _directory(path):
    path = Path(path)
    if path.is_symlink():
        raise RuntimeError("Refusing to install through a symbolic link: " + str(path))
    path.mkdir(mode=0o700, exist_ok=True)
    if not path.is_dir():
        raise RuntimeError("Expected a directory: " + str(path))


def _manifest(archive):
    infos = archive.infolist()
    if len(infos) > 200 or sum(i.file_size for i in infos) > 30 * 1024 * 1024:
        raise RuntimeError("The embedded pack exceeds its declared bounds.")
    members = set()
    for info in infos:
        p = PurePosixPath(info.filename)
        if (not p.parts or p.is_absolute() or ".." in p.parts or "\\" in info.filename
                or ":" in p.parts[0] or info.is_dir() or info.filename in members
                or stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1):
            raise RuntimeError("Unsafe or repeated embedded pack member: " + info.filename)
        members.add(info.filename)
    manifest = json.loads(archive.read("PACK_MANIFEST.json"))
    if manifest.get("format") != "dreamnav-parallel-pack-v1" or set(manifest["files"]) | {"PACK_MANIFEST.json"} != members:
        raise RuntimeError("The embedded pack manifest does not match its file list.")
    for name, expected in manifest["files"].items():
        data = archive.read(name)
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise RuntimeError("Embedded file checksum failed: " + name)
    return manifest


def _verify_release(release, manifest):
    for name, expected in manifest["files"].items():
        p = release / name
        if p.is_symlink() or not p.is_file():
            raise RuntimeError("Existing pack release is incomplete: " + str(p))
        data = p.read_bytes()
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise RuntimeError("Existing immutable pack release was modified: " + str(p))
    if json.loads((release / "PACK_MANIFEST.json").read_text()) != manifest:
        raise RuntimeError("Existing immutable release has a different manifest.")


def install_payload(payload, destination_home=None):
    if sys.version_info < (3, 8):
        raise RuntimeError("Python 3.8 or newer is required in the CPU session.")
    home = Path(destination_home).resolve() if destination_home is not None else Path.home().resolve()
    project = home / "DreamNav_Run"
    if not (project / "run.sh").is_file() or not (project / "scripts/experiment.py").is_file():
        raise RuntimeError("The existing project is missing at {}. Open the same CPU HPC service/account used for training.".format(project))
    root = home / "DreamNav_ParallelPack"
    _directory(root)
    releases = root / "releases"
    _directory(releases)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            manifest = _manifest(archive)
            # Content identity, not ZIP timestamps/compression, determines the
            # release. Pasting and extracting the same pack must share state.
            identity = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True,
                                                separators=(",", ":")).encode()).hexdigest()
            release = releases / identity[:20]
            control = project / "workflow/finish-parallel/control.json"
            if control.is_file():
                previous = json.loads(control.read_text())
                existing_pack = previous.get("pack_root")
                if existing_pack and Path(existing_pack).resolve() != release:
                    raise RuntimeError("Another immutable completion pack already manages this experiment at {}. "
                                       "Its jobs and current helper were preserved.".format(existing_pack))
            if release.is_symlink():
                raise RuntimeError("Refusing an existing release symlink.")
            if release.exists():
                _verify_release(release, manifest)
            else:
                staging = Path(tempfile.mkdtemp(prefix=".install-", dir=str(releases)))
                try:
                    for info in archive.infolist():
                        dest = staging.joinpath(*PurePosixPath(info.filename).parts)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(info) as source, dest.open("xb") as target:
                            shutil.copyfileobj(source, target)
                        os.chmod(str(dest), 0o700 if dest.suffix == ".sh" else 0o600)
                    _verify_release(staging, manifest)
                    # The install lock serializes our releases; normal rename
                    # avoids the unsupported renameat2/NOREPLACE call.
                    os.rename(str(staging), str(release))
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
        # Convenience wrapper is replaced only if it was created by this pack.
        helper = home / "dreamnav_parallel.sh"
        marker = "# Managed by DreamNav parallel pack; safe entry point."
        if helper.is_symlink():
            raise RuntimeError("Refusing to overwrite an unrelated helper symlink: " + str(helper))
        if helper.exists() and marker not in helper.read_text():
            raise RuntimeError("An unrelated dreamnav_parallel.sh exists and was preserved.")
        body = "#!/usr/bin/env bash\n" + marker + "\nexec bash " + shlex.quote(str(release / "finish.sh")) + ' "$@"\n'
        fd, temp = tempfile.mkstemp(prefix=".dreamnav-finish-entry-", dir=str(home))
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temp, 0o700)
            os.replace(temp, str(helper))
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    print("Parallel completion pack verified and installed. Existing experiment source was preserved.", flush=True)
    print("Checking recorded jobs and queuing remaining work...", flush=True)
    return release


def main():
    parser_error = "Use the supplied PASTE_IN_CPU_TERMINAL.txt, or run this installer from an extracted verified code pack."
    folder = Path(__file__).resolve().parent
    manifest_path = folder / "PACK_MANIFEST.json"
    if not manifest_path.is_file():
        print(parser_error, file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text())
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(set(manifest["files"]) | {"PACK_MANIFEST.json"}):
            archive.writestr(name, (folder / name).read_bytes())
    try:
        release = install_payload(content.getvalue())
        return subprocess.call(["bash", str(release / "finish.sh"), "start", "--project", str(Path.home() / "DreamNav_Run")])
    except Exception as error:
        print("INSTALLATION STOPPED: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
