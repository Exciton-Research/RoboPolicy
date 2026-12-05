"""Portable artifacts, hashes and exact simulator observation/action contracts."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath

from robogogogo_sdk.datasets import canonical_contract, contract_hash  # noqa: F401


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    path = Path(path)
    if path.stat().st_size > 8_000_000:
        raise ValueError("JSON metadata exceeds 8 MB")
    return json.loads(path.read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def relative_file(root, name):
    pure = PurePosixPath(name)
    if not name or pure.is_absolute() or ".." in pure.parts or "\\" in name:
        raise ValueError("Artifact files require safe relative paths")
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Artifact path escapes its root")
    return path


def verify_artifact(folder):
    folder = Path(folder)
    manifest = read_json(folder / "artifact.json")
    if manifest.get("schema") != "robopolicy-artifact-v1" or not isinstance(
        manifest.get("files"), dict
    ):
        raise ValueError("Unsupported policy artifact manifest")
    for name in ("config.json", "processor.json", "environment.json", "model.safetensors"):
        if name not in manifest["files"]:
            raise ValueError(f"Policy artifact is missing {name}")
    for name, expected in manifest["files"].items():
        if sha256(relative_file(folder, name)) != expected:
            raise ValueError(f"Policy artifact file changed: {name}")
    return manifest
