#!/usr/bin/env python3
"""Restore the omitted original flight data without changing saved research results."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
EXPECTED = "eb30f418b6fb387d06a36d9eb658c090ea442ec2b7aef233fed8976dffd9e9ec"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original DreamNav_Run.zip")
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve(strict=True)
    if sha256(archive) != EXPECTED:
        parser.error("Archive does not match the exact original DreamNav_Run.zip release.")
    root = ROOT.resolve()
    manifest = json.loads((root / "bundle_manifest.json").read_text())["files"]
    wanted = {k: v for k, v in manifest.items() if k.startswith("data/") and k.endswith(".npz")}
    # First check all existing destinations, before adding anything.
    for name, expected in wanted.items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or "\\" in name:
            parser.error("Unsafe manifest path: " + name)
        dest = root.joinpath(*rel.parts)
        if not dest.resolve().is_relative_to(root) or dest.is_symlink():
            parser.error("Unsafe destination: " + name)
        if dest.exists() and (not dest.is_file() or dest.stat().st_size != expected["bytes"] or sha256(dest) != expected["sha256"]):
            parser.error("Different existing recording preserved: " + name)
    restored = 0
    with zipfile.ZipFile(archive) as z:
        for n, (name, expected) in enumerate(wanted.items(), 1):
            dest = root / name
            if not dest.exists():
                payload = z.read("DreamNav_Run/" + name)
                if len(payload) != expected["bytes"] or hashlib.sha256(payload).hexdigest() != expected["sha256"]:
                    parser.error("Recording checksum mismatch: " + name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive creation refuses to overwrite a file created concurrently.
                with dest.open("xb") as stream:
                    stream.write(payload)
                restored += 1
            if n % 250 == 0 or n == len(wanted):
                print(f"Verified/restored {n}/{len(wanted)} recordings", flush=True)
    print(f"DATA READY: {len(wanted)} verified recordings ({restored} newly restored).")


if __name__ == "__main__":
    main()
