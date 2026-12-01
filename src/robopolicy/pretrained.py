"""Pinned, bounded public native weights and tokenizer/config assets."""

import math
from pathlib import Path

from .artifacts import read_json, relative_file, sha256, write_json


def inspect_pretrained(repo_id, *, revision=None, assets_only=False):
    from huggingface_hub import HfApi
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    selected = []
    for item in info.siblings:
        path = Path(item.rfilename)
        # Select data assets, never repository Python, pickle weights or ONNX variants.
        if len(path.parts) != 1 or path.name.startswith("."):
            continue
        if path.suffix not in {".json", ".txt", ".model", ".safetensors", ".md"}:
            continue
        if assets_only and path.suffix == ".safetensors":
            continue
        selected.append(
            {
                "path": item.rfilename,
                "bytes": item.size,
                "sha256": getattr(getattr(item, "lfs", None), "sha256", None),
            }
        )
    names = {item["path"] for item in selected}
    if "config.json" not in names or (not assets_only and "model.safetensors" not in names):
        raise ValueError(
            "Expected config.json and single-file native model.safetensors (or --assets-only)"
        )
    if any(item["bytes"] is None for item in selected):
        raise ValueError("Cannot establish the selected public model download size")
    return {
        "schema": "robopolicy-pretrained-source-v1",
        "repo_id": repo_id,
        "revision": info.sha,
        "license": (info.card_data or {}).get("license"),
        "assets_only": assets_only,
        "selected_bytes": sum(item["bytes"] for item in selected),
        "files": selected,
    }


def download_pretrained(repo_id, output, *, revision=None, max_gb=2, assets_only=False):
    from huggingface_hub import snapshot_download

    output = Path(output).expanduser()
    if output.exists():
        raise ValueError("Public model downloads are immutable; choose a fresh output directory")
    if not math.isfinite(max_gb) or max_gb <= 0:
        raise ValueError("Choose a positive finite download budget")
    report = inspect_pretrained(repo_id, revision=revision, assets_only=assets_only)
    if report["selected_bytes"] > max_gb * 1e9:
        raise ValueError(
            f"Public model needs {report['selected_bytes'] / 1e9:.3f} GB, above --max-gb {max_gb:g}"
        )
    output.mkdir(parents=True)
    report["complete"] = False
    write_json(output / "pretrained-source.json", report)
    print(
        f"[model] {repo_id}@{report['revision']} · {report['selected_bytes'] / 1e6:.1f} MB",
        flush=True,
    )
    snapshot_download(
        repo_id,
        revision=report["revision"],
        allow_patterns=[item["path"] for item in report["files"]],
        local_dir=output / "data",
        max_workers=4,
    )
    report["downloaded_files"] = {}
    for item in report["files"]:
        digest = sha256(relative_file(output / "data", item["path"]))
        if item["sha256"] and digest != item["sha256"]:
            raise ValueError(f"Public model checksum mismatch: {item['path']}")
        report["downloaded_files"][item["path"]] = digest
    report["complete"] = True
    write_json(output / "pretrained-source.json", report)
    return report


def verified_pretrained(path, *, assets_only=False, expected=None):
    root = Path(path).expanduser().resolve()
    report = read_json(root / "pretrained-source.json")
    if (
        report.get("schema") != "robopolicy-pretrained-source-v1"
        or report.get("complete") is not True
        or report.get("assets_only") is not assets_only
        or not report.get("downloaded_files")
    ):
        raise ValueError("Expected a completed verified public model or asset download")
    for key, value in (expected or {}).items():
        if report.get(key) != value:
            raise ValueError(f"Pretrained {key} differs from the recipe pin")
    for name, expected_hash in report["downloaded_files"].items():
        if sha256(relative_file(root / "data", name)) != expected_hash:
            raise ValueError(f"Public model file changed: {name}")
    if "config.json" not in report["downloaded_files"] or (
        not assets_only and "model.safetensors" not in report["downloaded_files"]
    ):
        raise ValueError("Public model inventory is missing config or weights")
    return root / "data", report, sha256(root / "pretrained-source.json")
