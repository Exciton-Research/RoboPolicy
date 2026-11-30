import shutil
import sys
import types
from types import SimpleNamespace

import pytest
from test_releases import prepare

from robopolicy.artifacts import read_json, sha256, write_json
from robopolicy.catalog import catalog_results
from robopolicy.release_hub import fetch_release, publish_release
from robopolicy.releases import verify_release


@pytest.fixture
def bundle(release_source, tmp_path):
    output = tmp_path / "models/test-model/0.1.0"
    prepare(release_source, output)
    return output


@pytest.fixture
def fake_hub(bundle, monkeypatch):
    calls = []
    revision = "c" * 40

    class API:
        def __init__(self, **kwargs):
            calls.append("api")

        def whoami(self):
            return {"name": "test"}

        def model_info(self, repo, **kwargs):
            return SimpleNamespace(
                sha=revision,
                siblings=[
                    SimpleNamespace(
                        rfilename=p.relative_to(bundle).as_posix(), size=p.stat().st_size
                    )
                    for p in bundle.rglob("*")
                    if p.is_file()
                ],
            )

        def list_repo_refs(self, *args):
            return SimpleNamespace(tags=[])

        def create_repo(self, **kwargs):
            calls.append("create")

        def upload_folder(self, **kwargs):
            expected = {"release.json", *verify_release(bundle)["files"]}
            assert set(kwargs["allow_patterns"]) == expected
            calls.append("upload")
            return SimpleNamespace(oid=revision)

        def create_tag(self, **kwargs):
            assert kwargs["revision"] == revision and kwargs["tag"] == "v0.1.0"
            calls.append("tag")

    def download(repo, name, **kwargs):
        assert kwargs["revision"] == revision
        return str(bundle / name)

    def snapshot(repo, **kwargs):
        assert kwargs["revision"] == revision
        assert set(kwargs["allow_patterns"]) == {"release.json", *verify_release(bundle)["files"]}
        shutil.copytree(bundle, kwargs["local_dir"], dirs_exist_ok=True)
        cache = kwargs["local_dir"] / ".cache/huggingface"
        cache.mkdir(parents=True)
        write_json(cache / "local.json", {"cache_path": "/" + "home" + "/cache-user/data"})
        calls.append("download")

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi, hub.get_token, hub.hf_hub_download, hub.snapshot_download = (
        API,
        lambda: "test",
        download,
        snapshot,
    )
    utils = types.ModuleType("huggingface_hub.utils")
    utils.validate_repo_id = lambda name: None
    utils.RepositoryNotFoundError = type("RepositoryNotFoundError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return hub, calls


def test_publication_dry_run_needs_no_authentication_or_api(bundle, fake_hub):
    hub, calls = fake_hub
    hub.get_token = lambda: None
    plan = publish_release(bundle, "org/model", dry_run=True)
    assert not plan["published"] and plan["tag"] == "v0.1.0"
    assert calls == []
    with pytest.raises(RuntimeError, match="authentication"):
        publish_release(bundle, "org/model")
    assert calls == []


def test_publication_is_allowlisted_and_receipt_is_outside_release(bundle, fake_hub):
    _, calls = fake_hub
    receipt = publish_release(bundle, "org/model")
    assert receipt["published"] and receipt["revision"] == "c" * 40
    assert calls[-3:] == ["create", "upload", "tag"]
    verify_release(bundle)
    assert (bundle.parent / "0.1.0.publication.json").is_file()


def test_remote_version_tag_cannot_be_overwritten(bundle, fake_hub):
    hub, calls = fake_hub
    hub.HfApi.list_repo_refs = lambda *args: SimpleNamespace(tags=[SimpleNamespace(name="v0.1.0")])
    with pytest.raises(ValueError, match="already exists"):
        publish_release(bundle, "org/model")
    assert "upload" not in calls


def test_tag_failure_retains_uploaded_commit_receipt(bundle, fake_hub):
    hub, _ = fake_hub

    def fail(*args, **kwargs):
        raise OSError("connection interrupted")

    hub.HfApi.create_tag = fail
    with pytest.raises(RuntimeError, match="Files uploaded"):
        publish_release(bundle, "org/model")
    receipt = read_json(bundle.parent / "0.1.0.publication.json")
    assert receipt["stage"] == "uploaded_untagged" and not receipt["published"]
    assert receipt["revision"] == "c" * 40


def test_download_pins_revision_and_verifies_round_trip(bundle, fake_hub, tmp_path):
    output = tmp_path / "downloaded"
    receipt = fetch_release("org/model", output, revision="main")
    assert receipt["revision"] == "c" * 40
    assert sha256(output / "model.safetensors") == sha256(bundle / "model.safetensors")
    verify_release(output)
    assert (tmp_path / "downloaded.download.json").is_file()


def test_download_budget_rejects_before_creating_target(bundle, fake_hub, tmp_path):
    output = tmp_path / "too-large"
    with pytest.raises(ValueError, match="above"):
        fetch_release("org/model", output, max_gb=1e-12)
    assert not output.exists()
    assert "download" not in fake_hub[1]


def test_catalog_keeps_evidence_scoped_and_rejects_stale_receipt(bundle, tmp_path):
    report = catalog_results(tmp_path / "models", tmp_path / "results/index")
    entry = report["models"][0]
    assert entry["evidence_kind"] == "simulation" and entry["publication"] is None
    assert "prepared locally" in (tmp_path / "results/index.md").read_text()
    write_json(bundle.parent / "0.1.0.publication.json", {"release_sha256": "wrong"})
    with pytest.raises(ValueError, match="different"):
        catalog_results(tmp_path / "models", tmp_path / "results/index")
    assert read_json(tmp_path / "results/index.json")["models"][0]["publication"] is None
