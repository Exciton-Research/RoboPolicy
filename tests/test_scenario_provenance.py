"""Dataset loading verifies authoring lineage without importing authoring plugins."""

import json

import pytest
import robogogogo_sdk.datasets as datasets

from robopolicy.artifacts import sha256
from robopolicy.benchmark import dataset_manifest


def test_scenario_provenance_changed_after_export_is_rejected(tmp_path, monkeypatch):
    source = tmp_path / "scenario.json"
    source.write_text(json.dumps({"instruction": "Reach the block"}))
    manifest = {"source_provenance_sha256": sha256(source)}
    monkeypatch.setattr(datasets, "read_dataset_manifest", lambda path: manifest)
    assert dataset_manifest(tmp_path)[1] == manifest
    source.write_text(json.dumps({"instruction": "Move a different object"}))
    with pytest.raises(ValueError, match="provenance changed"):
        dataset_manifest(tmp_path)


def test_invalid_component_lock_is_rejected_without_provider(tmp_path, monkeypatch):
    source = tmp_path / "scenario.json"
    source.write_text(json.dumps({"resolution": {"schema": "invented"}}))
    manifest = {"source_provenance_sha256": sha256(source)}
    monkeypatch.setattr(datasets, "read_dataset_manifest", lambda path: manifest)
    with pytest.raises(ValueError):
        dataset_manifest(tmp_path)
