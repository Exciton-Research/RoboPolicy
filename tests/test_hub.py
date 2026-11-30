import sys
import types
from types import SimpleNamespace

import pytest

from robopolicy.artifacts import write_json
from robopolicy.hub import download_dataset, inspect_dataset, selected_files


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    metadata = tmp_path / "info.json"
    write_json(metadata, {"features": {"action": {"shape": [6]}}, "total_episodes": 50})
    info = SimpleNamespace(
        sha="a" * 40,
        card_data={"license": "apache-2.0"},
        siblings=[
            SimpleNamespace(rfilename="meta/info.json", size=metadata.stat().st_size, lfs=None),
            SimpleNamespace(
                rfilename="videos/top/chunk-000/file-000.mp4", size=500_000_000, lfs=None
            ),
        ],
    )
    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = lambda: SimpleNamespace(dataset_info=lambda *a, **k: info)
    hub.hf_hub_download = lambda *a, **k: str(metadata)

    def snapshot(repo, **kwargs):
        assert kwargs["revision"] == "a" * 40
        root = kwargs["local_dir"]
        (root / "meta").mkdir(parents=True)
        (root / "meta/info.json").write_bytes(metadata.read_bytes())

    hub.snapshot_download = snapshot
    utils = types.ModuleType("huggingface_hub.utils")
    utils.validate_repo_id = lambda name: None
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return info


def test_metadata_is_revision_pinned_and_preserves_unknown_semantics(fake_hub):
    report = inspect_dataset("owner/data")
    assert report["revision"] == "a" * 40
    assert report["features"]["action"]["shape"] == [6]
    assert "simulator" in report["compatibility"]
    assert len(selected_files(report, True)) == 1
    assert len(selected_files(report)) == 2


def test_size_budget_rejects_before_creating_output(fake_hub, tmp_path):
    output = tmp_path / "data"
    with pytest.raises(ValueError, match="above"):
        download_dataset("owner/data", output, max_gb=0.001)
    assert not output.exists()


def test_metadata_download_is_complete_and_immutable(fake_hub, tmp_path):
    output = tmp_path / "data"
    report = download_dataset("owner/data", output, metadata_only=True)
    assert report["complete"] and report["metadata_only"]
    assert "meta/info.json" in report["downloaded_files"]
    with pytest.raises(ValueError, match="immutable"):
        download_dataset("owner/data", output)
