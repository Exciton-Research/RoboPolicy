import copy

import pytest

from robopolicy.artifacts import sha256, write_json
from robopolicy.libero import LIBERO_ASSETS, compare_libero, verified_simulator_assets
from robopolicy.upstream import load_recipe


def test_libero_uses_native_flags_and_rejects_missing_or_duplicate_tasks():
    request = {
        "task_ids": [0, 1],
        "suite": "libero_spatial",
        "episodes": 2,
        "batch_size": 2,
        "seed": 1000,
        "device": "cuda",
        "tf32": True,
        "pretrained": {
            "source_manifest_sha256": "a" * 64,
            "source": {"downloaded_files": {"model.safetensors": "b" * 64}},
        },
        "sim_assets": {"source_manifest_sha256": "c" * 64},
    }
    tasks = {str(i): {"instruction": f"task {i}"} for i in range(2)}
    raw = {
        "per_task": [
            {"task_group": "libero_spatial", "task_id": i, "metrics": {"successes": [True, False]}}
            for i in range(2)
        ],
        "overall": {"n_success": 2},
    }
    result = compare_libero(raw, request, tasks)
    assert result["metrics"]["success_rate"] == 0.5
    assert result["protocol"]["step_cap"] == 280
    assert result["reference"]["published_success_rate"] is None
    assert result["tasks"][1]["instruction"] == "task 1"
    for bad in (
        dict(raw, per_task=raw["per_task"][:1]),
        dict(raw, per_task=[raw["per_task"][0]] * 2),
        dict(raw, overall={"n_success": 4}),
    ):
        with pytest.raises(ValueError):
            compare_libero(bad, request, tasks)
    bad = copy.deepcopy(raw)
    bad["per_task"][0]["metrics"]["successes"] = [1, 0]
    with pytest.raises(ValueError, match="invalid"):
        compare_libero(bad, request, tasks)


def test_assets_are_pinned_completed_and_checked(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "mesh.obj").write_bytes(b"mesh")
    manifest = {
        "schema": "robopolicy-simulator-assets-v1",
        "benchmark": "libero",
        **LIBERO_ASSETS,
        "complete": True,
        "files": [{"path": "mesh.obj"}],
        "downloaded_files": {"mesh.obj": sha256(data / "mesh.obj")},
    }
    write_json(tmp_path / "simulator-assets.json", manifest)
    assert verified_simulator_assets(tmp_path)[0] == data
    manifest["revision"] = "0" * 40
    write_json(tmp_path / "simulator-assets.json", manifest)
    with pytest.raises(ValueError, match="revision"):
        verified_simulator_assets(tmp_path)
    manifest.update(LIBERO_ASSETS)
    write_json(tmp_path / "simulator-assets.json", manifest)
    (data / "mesh.obj").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verified_simulator_assets(tmp_path)


def test_libero_recipe_derives_dimensions_and_uses_base_weights():
    recipe = load_recipe("smolvla-libero")
    assert recipe["dataset_repo"] == "lerobot/libero"
    assert recipe["pretrained"]["repo_id"] == "lerobot/smolvla_base"
    assert recipe["config"]["policy"]["input_features"] == {}
    assert recipe["config"]["policy"]["output_features"] == {}
    assert (
        recipe["config"]["rename_map"]["observation.images.image2"] == "observation.images.camera2"
    )
