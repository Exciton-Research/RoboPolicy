import hashlib
import sys
from types import SimpleNamespace

import pytest

from robopolicy.artifacts import read_json, sha256, write_json
from robopolicy.lerobot_backend import prepare_public_initialization
from robopolicy.pretrained import download_pretrained, verified_pretrained
from robopolicy.upstream import load_recipe, train_upstream


def model_fixture(root, *, assets_only=False, repo="example/model", revision="a" * 40):
    data = root / "data"
    data.mkdir(parents=True)
    write_json(
        data / "config.json",
        {"type": "smolvla", "load_vlm_weights": True, "train_expert_only": True},
    )
    if not assets_only:
        (data / "model.safetensors").write_bytes(b"weights")
        write_json(
            data / "policy_preprocessor.json",
            {
                "steps": [
                    {
                        "registry_name": "tokenizer_processor",
                        "config": {"tokenizer_name": "remote/unpinned"},
                    }
                ]
            },
        )
    report = {
        "schema": "robopolicy-pretrained-source-v1",
        "complete": True,
        "assets_only": assets_only,
        "repo_id": repo,
        "revision": revision,
        "downloaded_files": {p.name: sha256(p) for p in data.iterdir()},
    }
    write_json(root / "pretrained-source.json", report)
    return {
        "path": str(root),
        "source": report,
        "source_manifest_sha256": sha256(root / "pretrained-source.json"),
    }


def test_public_download_is_bounded_pinned_and_excludes_executable_formats(tmp_path, monkeypatch):
    huggingface_hub = SimpleNamespace(HfApi=None, snapshot_download=None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    monkeypatch.setitem(
        sys.modules, "huggingface_hub.utils", SimpleNamespace(validate_repo_id=lambda repo: None)
    )

    payloads = {
        "config.json": b'{"type":"diffusion"}',
        "model.safetensors": b"weights",
        "README.md": b"public model",
        "remote.py": b"no",
        "model.bin": b"pickle",
        "onnx/model.safetensors": b"variant",
    }
    info = SimpleNamespace(
        sha="b" * 40,
        card_data={"license": "apache-2.0"},
        siblings=[
            SimpleNamespace(
                rfilename=name,
                size=len(data),
                lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()),
            )
            for name, data in payloads.items()
        ],
    )
    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=lambda *a, **kw: info)
    )
    calls = []

    def snapshot(repo, **kw):
        calls.append(kw)
        root = kw["local_dir"]
        root.mkdir(parents=True)
        for name in kw["allow_patterns"]:
            (root / name).write_bytes(payloads[name])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    with pytest.raises(ValueError, match="above --max-gb"):
        download_pretrained("example/model", tmp_path / "too-big", max_gb=1e-12)
    assert not (tmp_path / "too-big").exists() and not calls
    output = tmp_path / "model"
    report = download_pretrained("example/model", output, max_gb=1)
    assert calls[0]["revision"] == "b" * 40
    assert set(report["downloaded_files"]) == {"config.json", "model.safetensors", "README.md"}
    verified_pretrained(output, expected={"revision": "b" * 40})
    (output / "data/model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verified_pretrained(output)


def test_pretrained_recipe_checks_identity_and_assets_without_starting_worker(tmp_path):
    recipe = load_recipe("smolvla-so100")
    public = model_fixture(
        tmp_path / "model",
        **{"repo": recipe["pretrained"]["repo_id"], "revision": recipe["pretrained"]["revision"]},
    )
    assets = model_fixture(
        tmp_path / "assets",
        assets_only=True,
        **{
            "repo": recipe["model_assets"]["repo_id"],
            "revision": recipe["model_assets"]["revision"],
        },
    )
    source = tmp_path / "dataset"
    (source / "data").mkdir(parents=True)
    (source / "data/verified").write_bytes(b"data")
    write_json(
        source / "dataset-source.json",
        {
            "complete": True,
            "metadata_only": False,
            "format": "lerobot",
            "repo_id": recipe["dataset_repo"],
            "revision": "c" * 40,
            "downloaded_files": {"verified": sha256(source / "data/verified")},
        },
    )
    with pytest.raises(ValueError, match="--pretrained"):
        train_upstream("smolvla-so100", source, tmp_path / "output", dry_run=True)
    plan = train_upstream(
        "smolvla-so100",
        source,
        tmp_path / "output",
        pretrained=public["path"],
        model_assets=assets["path"],
        dry_run=True,
    )
    assert plan["request"]["pretrained"]["source"] == public["source"]
    assert not (tmp_path / "output").exists()
    with pytest.raises(ValueError, match="assets"):
        train_upstream(
            "smolvla-so100", source, tmp_path / "output", pretrained=public["path"], dry_run=True
        )
    with pytest.raises(ValueError, match="pin"):
        verified_pretrained(public["path"], expected={"revision": "d" * 40})


def test_local_pretrained_view_pins_tokenizer_and_never_modifies_source(tmp_path):
    public = model_fixture(tmp_path / "model")
    assets = model_fixture(tmp_path / "assets", assets_only=True)
    run = tmp_path / "run"
    run.mkdir()
    config = {"policy": {"type": "smolvla", "device": "cpu", "push_to_hub": False}}
    metadata = prepare_public_initialization(
        {"pretrained": public, "model_assets": assets}, run, config
    )
    assert config["policy"]["load_vlm_weights"] is False
    assert config["policy"]["train_expert_only"] is True
    assert config["policy"]["vlm_model_name"] == str(run / "model-assets")
    assert read_json(run / "initial-model/policy_preprocessor.json")["steps"][0]["config"][
        "tokenizer_name"
    ] == str(run / "model-assets")
    assert metadata["path"] == "model-assets"
    verified_pretrained(public["path"])
    verified_pretrained(assets["path"], assets_only=True)
    assert read_json(tmp_path / "model/data/config.json")["load_vlm_weights"] is True


def test_pretrained_worker_rechecks_manifest_before_materializing(tmp_path):
    public = model_fixture(tmp_path / "model")
    report = read_json(tmp_path / "model/pretrained-source.json")
    report["license"] = "changed"
    write_json(tmp_path / "model/pretrained-source.json", report)
    with pytest.raises(ValueError, match="changed after"):
        prepare_public_initialization(
            {"pretrained": public}, tmp_path / "run", {"policy": {"type": "smolvla"}}
        )


def test_offline_evidence_is_bound_only_to_final_checkpoint_validation(tmp_path):
    from robopolicy.lerobot_backend import write_offline_evidence

    metadata = {
        "policy_type": "smolvla",
        "dataset": {"repo_id": "example/data", "revision": "a" * 40},
        "files": {"model.safetensors": "b" * 64},
        "split": {
            "train_episodes": [0],
            "validation_episodes": [1],
            "normalization": "training only",
        },
    }
    assert (
        write_offline_evidence(
            tmp_path, metadata, steps=10, validation=[{"step": 5, "native_eval_loss": 1.0}]
        )
        is None
    )
    assert not (tmp_path / "offline-validation.json").exists()
    rows = [{"step": 10, "native_eval_loss": 0.5}]
    name = write_offline_evidence(tmp_path, metadata, steps=10, validation=rows)
    evidence = read_json(tmp_path / name)
    assert evidence["model_sha256"] == "b" * 64
    assert "flow-matching" in evidence["evaluation_unit"]
    assert "RGB normalizer is identity" in evidence["normalization"]
    assert evidence["validation"] == rows
    rows[0]["native_eval_loss"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        write_offline_evidence(tmp_path, metadata, steps=10, validation=rows)
