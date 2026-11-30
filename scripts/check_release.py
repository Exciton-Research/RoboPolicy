"""Inspect source and built archives for missing files and accidental local artifacts."""

import argparse
import re
import tarfile
import zipfile
from email import message_from_bytes
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = {"runs", ".venv", ".git", ".github", "__pycache__", "node_modules", ".pytest_cache"}
SECRET = re.compile(
    rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----|/(?:home|Users)/[^/\s]+/"
)


def check_members(members):
    for name, contents in members:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or set(path.parts) & PRIVATE:
            raise ValueError(f"Unexpected release path: {name}")
        if path.name.startswith(".env") or path.suffix in {
            ".zip",
            ".safetensors",
            ".pt",
            ".pth",
            ".pyc",
            ".hdf5",
            ".h5",
            ".mp4",
            ".npy",
        }:
            raise ValueError(f"Local artifact in release: {name}")
        if SECRET.search(contents):
            raise ValueError(f"Potential private content in {name}; inspect locally")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    archives = sorted(args.dist.glob("*.whl")) + sorted(args.dist.glob("*.tar.gz"))
    if len(archives) != 2:
        raise ValueError("Build exactly one wheel and one sdist in a clean dist directory")
    for archive in archives:
        if archive.suffix == ".whl":
            with zipfile.ZipFile(archive) as package:
                members = [
                    (name, package.read(name))
                    for name in package.namelist()
                    if not name.endswith("/")
                ]
        else:
            with tarfile.open(archive) as package:
                members = [
                    (item.name, package.extractfile(item).read())
                    for item in package.getmembers()
                    if item.isfile()
                ]
        check_members(members)
        names = [name for name, _ in members]
        if not any(name.endswith("/LICENSE") for name in names) or not any(
            name.endswith("/NOTICE") for name in names
        ):
            raise ValueError("Legal files missing")
        for name, contents in members:
            if name.endswith(("/METADATA", "/PKG-INFO")):
                metadata = message_from_bytes(contents)
                if (
                    metadata["Name"] != "robopolicy"
                    or metadata["License-Expression"] != "Apache-2.0"
                ):
                    raise ValueError("Distribution identity/license metadata changed")
        print(f"Checked {archive.name}: {len(members)} files, no local runs/weights/environments")


if __name__ == "__main__":
    main()
