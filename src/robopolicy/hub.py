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
