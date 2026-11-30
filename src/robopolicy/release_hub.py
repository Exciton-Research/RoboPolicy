"""Explicit Hub publication and revision-pinned, bounded release downloads."""

import math
from glob import escape
from pathlib import Path

from .artifacts import read_json, relative_file, sha256, write_json
from .releases import ALLOWED_SUFFIXES, SCHEMA, verify_release


def publish_release(release, repo_id, *, private=False, dry_run=False):
    from huggingface_hub import HfApi, get_token, hf_hub_download
    from huggingface_hub.utils import RepositoryNotFoundError, validate_repo_id

    validate_repo_id(repo_id)
    folder = Path(release).resolve()
    manifest = verify_release(folder)
    names = ["release.json", *sorted(manifest["files"])]
    plan = {
        "repo_id": repo_id,
        "tag": "v" + manifest["version"],
        "private": private,
        "files": names,
        "bytes": sum(item["bytes"] for item in manifest["files"].values()),
        "published": False,
    }
    if dry_run:
        return plan
    token = get_token()
    if not token:
        raise RuntimeError(
            "Hugging Face authentication is unavailable. Run hf auth login in a Hub-enabled environment. No files uploaded."
        )
    api = HfApi(token=token)
    api.whoami()
    try:
        remote = api.model_info(repo_id)
    except RepositoryNotFoundError:
        remote = None
    if remote is not None:
        plan["private"] = getattr(remote, "private", private)
        names_on_hub = {item.rfilename for item in remote.siblings}
        if "release.json" in names_on_hub:
            previous = read_json(
                hf_hub_download(repo_id, "release.json", revision=remote.sha, token=token)
            )
            if previous["model_id"] != manifest["model_id"]:
                raise ValueError("Target repository belongs to a different model release")
        elif names_on_hub - {".gitattributes", "README.md"}:
            raise ValueError("Use a model repository dedicated to this release family")
        if plan["tag"] in {ref.name for ref in api.list_repo_refs(repo_id).tags}:
            raise ValueError("That immutable model version already exists; prepare a new version")
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=folder,
        allow_patterns=[escape(name) for name in names],
        commit_message=f"Release {manifest['model_id']} {manifest['version']}",
    )
    receipt = {
        **plan,
        "published": False,
        "stage": "uploaded_untagged",
        "revision": commit.oid,
        "release_sha256": sha256(folder / "release.json"),
        "url": f"https://huggingface.co/{repo_id}/tree/{commit.oid}",
    }
    receipt_path = folder.parent / (folder.name + ".publication.json")
    write_json(receipt_path, receipt)
    try:
        api.create_tag(repo_id=repo_id, tag=plan["tag"], revision=commit.oid, repo_type="model")
    except Exception as error:
        raise RuntimeError(
            f"Files uploaded at {commit.oid}, but version tagging failed. See {receipt_path}"
        ) from error
    receipt.update(published=True, stage="tagged")
    write_json(receipt_path, receipt)
    return receipt


def fetch_release(repo_id, output, *, revision="main", max_gb=2.0, cache_dir=None):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    if not math.isfinite(max_gb) or max_gb <= 0:
        raise ValueError("Use a positive finite download budget")
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a fresh immutable release download directory")
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    source = hf_hub_download(repo_id, "release.json", revision=info.sha, cache_dir=cache_dir)
    manifest = read_json(source)
    if manifest.get("schema") != SCHEMA or not 1 <= len(manifest.get("files", {})) <= 256:
        raise ValueError("Unsupported release manifest or inventory size")
    sizes = {item.rfilename: item.size for item in info.siblings}
    total = 0
    for name, identity in manifest["files"].items():
        path = relative_file(output, name)
        if any(part.startswith(".") for part in Path(name).parts):
            raise ValueError("Remote model inventory must not include hidden cache files")
        if name != "LICENSE" and path.suffix not in ALLOWED_SUFFIXES:
            raise ValueError(
                "Model repositories may supply data/weights, not executable runtime code"
            )
        if (
            type(identity.get("bytes")) is not int
            or identity["bytes"] < 0
            or sizes.get(name) != identity["bytes"]
        ):
            raise ValueError("Remote release file sizes differ from the manifest")
        total += identity["bytes"]
    if total > max_gb * 1e9:
        raise ValueError(f"Release needs {total / 1e9:.3f} GB, above --max-gb {max_gb:g}")
    output.mkdir(parents=True)
    snapshot_download(
        repo_id,
        revision=info.sha,
        local_dir=output,
        cache_dir=cache_dir,
        allow_patterns=["release.json", *map(escape, manifest["files"])],
    )
    verify_release(output)
    receipt = {
        "repo_id": repo_id,
        "revision": info.sha,
        "release_sha256": sha256(output / "release.json"),
    }
    write_json(output.parent / (output.name + ".download.json"), receipt)
    return receipt
