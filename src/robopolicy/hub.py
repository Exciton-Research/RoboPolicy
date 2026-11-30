"""Inspect and fetch public LeRobot data without any simulator dependency."""

import fnmatch
import math
from pathlib import Path

from .artifacts import read_json, sha256, write_json


def inspect_dataset(repo_id, *, revision=None, cache_dir=None):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    info = HfApi().dataset_info(repo_id, revision=revision, files_metadata=True)
    filename = hf_hub_download(
        repo_id,
        "meta/info.json",
        repo_type="dataset",
        revision=info.sha,
        cache_dir=cache_dir,
    )
    metadata = read_json(filename)
    if not isinstance(metadata.get("features"), dict) or "action" not in metadata["features"]:
        raise ValueError("Expected a LeRobot dataset with feature metadata and actions")
    files = []
    for entry in info.siblings:
        lfs = getattr(entry, "lfs", None)
        files.append(
            {
                "path": entry.rfilename,
                "bytes": entry.size,
                "lfs_sha256": getattr(lfs, "sha256", None),
            }
        )
    return {
        "schema": "robopolicy-dataset-source-v1",
        "format": "lerobot",
        "repo_id": repo_id,
        "revision": info.sha,
        "license": (info.card_data or {}).get("license"),
        "codebase_version": metadata.get("codebase_version"),
        "robot_type": metadata.get("robot_type"),
        "fps": metadata.get("fps"),
        "total_episodes": metadata.get("total_episodes"),
        "total_frames": metadata.get("total_frames"),
        "features": metadata["features"],
        "splits": metadata.get("splits", {}),
        "files": files,
        "metadata_sha256": sha256(filename),
        "compatibility": "Feature shapes/names alone do not establish robot/controller compatibility. No simulator mapping inferred.",
    }


def selected_files(report, metadata_only=False):
    patterns = ["meta/*", "README.md"]
    if not metadata_only:
        patterns += ["data/*", "videos/*", "images/*"]
    return [f for f in report["files"] if any(fnmatch.fnmatch(f["path"], p) for p in patterns)]


def download_dataset(
    repo_id, output, *, revision=None, cache_dir=None, max_gb=2.0, metadata_only=False
):
    from huggingface_hub import snapshot_download

    if max_gb <= 0 or not math.isfinite(max_gb):
        raise ValueError("max_gb must be positive and finite")
    output = Path(output)
    if output.exists():
        raise ValueError("Dataset downloads are immutable; choose a fresh output directory")
    report = inspect_dataset(repo_id, revision=revision, cache_dir=cache_dir)
    files = selected_files(report, metadata_only)
    if not files or any(item["bytes"] is None for item in files):
        raise ValueError("Cannot establish the selected download size")
    size = sum(item["bytes"] for item in files)
    if size > max_gb * 1_000_000_000:
        raise ValueError(f"Download needs {size / 1e9:.3f} GB, above --max-gb {max_gb:g}")
    output.mkdir(parents=True)
    report.update(complete=False, metadata_only=metadata_only, selected_bytes=size)
    write_json(output / "dataset-source.json", report)
    print(
        f"[dataset] {repo_id}@{report['revision']} · {len(files)} files · {size / 1e6:.1f} MB",
        flush=True,
    )
    snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=report["revision"],
        allow_patterns=[item["path"] for item in files],
        local_dir=output / "data",
        cache_dir=cache_dir,
    )
    report["downloaded_files"] = {
        item["path"]: sha256(output / "data" / item["path"]) for item in files
    }
    for item in files:
        if item["lfs_sha256"] and report["downloaded_files"][item["path"]] != item["lfs_sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {item['path']}")
    report["complete"] = True
    write_json(output / "dataset-source.json", report)
    return report


def download_file(repo_id, filename, output, *, revision=None, cache_dir=None, max_gb=2.0):
    """Preserve a public robomimic HDF5 file and its source/license/checksum."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    output = Path(output)
    if output.exists():
        raise ValueError("Dataset downloads are immutable; choose a fresh output directory")
    if not math.isfinite(max_gb) or max_gb <= 0 or not filename.endswith((".hdf5", ".h5")):
        raise ValueError("Choose a native HDF5 file and a positive download budget")
    info = HfApi().dataset_info(repo_id, revision=revision, files_metadata=True)
    entry = next((f for f in info.siblings if f.rfilename == filename), None)
    if entry is None or entry.size is None:
        raise ValueError("File is absent or its download size is unknown")
    if entry.size > max_gb * 1e9:
        raise ValueError("File exceeds the download budget")
    output.mkdir(parents=True)
    report = {
        "schema": "robopolicy-dataset-source-v1",
        "format": "robomimic",
        "complete": False,
        "metadata_only": False,
        "repo_id": repo_id,
        "revision": info.sha,
        "license": (info.card_data or {}).get("license"),
        "filename": filename,
        "selected_bytes": entry.size,
    }
    write_json(output / "dataset-source.json", report)
    file = Path(
        hf_hub_download(
            repo_id,
            filename,
            repo_type="dataset",
            revision=info.sha,
            cache_dir=cache_dir,
            local_dir=output / "data",
        )
    )
    digest = sha256(file)
    expected = getattr(getattr(entry, "lfs", None), "sha256", None)
    if expected and digest != expected:
        raise ValueError("Dataset checksum differs from upstream metadata")
    report.update(complete=True, downloaded_files={filename: digest})
    write_json(output / "dataset-source.json", report)
    return report
