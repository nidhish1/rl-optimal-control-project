"""Attach the supplied dataset TAR without replacing the repository's course ledger.

Run from the project root:
    python scripts/attach_dreamnav_data.py /path/to/dreamnav-datasets.tar
Only regular .npz episode files and missing manifest.json files are copied.
Existing files must agree byte for byte. No archive code is executed.
"""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import tarfile


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def attach(archive, root):
    root = Path(root).resolve()
    if not (root / "dreamnav/config.py").is_file():
        raise ValueError("Run this command from the extracted DreamNav project folder.")
    added = matched = preserved_manifests = 0
    with tarfile.open(archive) as handle:
        for member in handle:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive path: {member.name}")
            if not member.isfile() or not path.parts or path.parts[0] != "data":
                continue
            if path.suffix != ".npz" and path.name != "manifest.json":
                continue
            target = root.joinpath(*path.parts)
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"Path escapes project: {member.name}")
            payload = handle.extractfile(member).read()
            if target.exists():
                if digest(target) == hashlib.sha256(payload).hexdigest():
                    matched += 1
                    continue
                if path.name == "manifest.json":
                    preserved_manifests += 1
                    continue
                raise ValueError(f"Existing episode differs: {target}. It was preserved.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            added += 1
    print(f"Attached {added} files; {matched} already matched; "
          f"preserved {preserved_manifests} existing newer manifests.")
    print("The repository's planned-ranges.json was preserved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    attach(args.archive, args.root)
