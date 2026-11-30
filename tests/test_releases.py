import json

import pytest
import torch

from robopolicy.artifacts import read_json, sha256, write_json
from robopolicy.releases import prepare_release, release_workflow, verify_release
from robopolicy.results import normalize_evidence, wilson_interval
from robopolicy.robomimic_backend import load_native_checkpoint, verified_checkpoint


@pytest.fixture
def release_source(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    native = {
        "algo_name": "bc",
        "model": {
            "nets": {"policy.w": torch.tensor([1.0, 2.0])},
            "optimizers": {"not_for_inference": torch.zeros(500)},
        },
        "config": json.dumps(
            {
                "train": {
                    "data": [{"path": "/training-host/private.hdf5"}],
                    "output_dir": "/training-host/outputs",
                }
            }
        ),
        "env_metadata": {
            "env_name": "Lift",
            "env_kwargs": {"robots": ["Panda"], "control_freq": 20},
        },
        "shape_metadata": {"all_shapes": {"robot.q": [2]}, "ac_dim": 2},
    }
    torch.save(native, root / "model.pth")
    definition = {
        "schema": "robopolicy-robomimic-environment-v1",
        "env_metadata": native["env_metadata"],
        "shape_metadata": native["shape_metadata"],
        "instruction": "Lift the cube.",
        "observation_modalities": {"low_dim": ["robot.q"], "rgb": []},
        "runtime_versions": {},
    }
    write_json(root / "environment.json", definition)
    metadata = {
        "format": "robomimic-native",
        "backend_version": "0.5.0",
        "checkpoint": "model.pth",
        "checkpoint_sha256": sha256(root / "model.pth"),
        "environment": "environment.json",
        "environment_sha256": sha256(root / "environment.json"),
        "policy_type": "BC-RNN",
        "scope": "Native state-policy validation",
        "source": {"repo_id": "example/dataset", "revision": "a" * 40, "license": "mit"},
    }
    write_json(root / "external-checkpoint.json", metadata)
    evidence = {
        "schema": "robopolicy-native-evaluation-v1",
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "step_cap": 400,
        "successes": 1,
        "trials": [
            {"seed": 0, "steps": 45, "success": True, "return": 1.0},
            {"seed": 1, "steps": 400, "success": False, "return": 0.0},
        ],
    }
    write_json(tmp_path / "evidence.json", evidence)
    return root, tmp_path / "evidence.json"


def prepare(source, output):
    return prepare_release(
        source[0],
        output,
        evidence=source[1],
        model_id="test-model",
        version="0.1.0",
        license="apache-2.0",
    )


def test_portable_release_keeps_only_inference_weights(release_source, tmp_path):
    output = tmp_path / "release"
    prepare(release_source, output)
    release = verify_release(output)
    assert not list(output.rglob("*.pth"))
    assert release["workbench_status"] == "supported"
    native = load_native_checkpoint(verified_checkpoint(output)[2])
    assert set(native["model"]) == {"nets"}
    torch.testing.assert_close(native["model"]["nets"]["policy.w"], torch.tensor([1.0, 2.0]))
    assert "/training-host" not in (output / "native-metadata.json").read_text()
    assert (
        read_json(output / "results/evaluation.json")["metrics"]["known_outcome_success_rate"]
        == 0.5
    )
    assert "model-index:" in (output / "README.md").read_text()


def test_mismatched_evidence_cannot_be_attached_to_model(release_source, tmp_path):
    report = read_json(release_source[1])
    report["checkpoint_sha256"] = "b" * 64
    write_json(release_source[1], report)
    output = tmp_path / "release"
    with pytest.raises(ValueError, match="different checkpoint"):
        prepare(release_source, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".pending-*"))


def test_release_tampering_and_unlisted_files_are_rejected(release_source, tmp_path):
    output = tmp_path / "release"
    prepare(release_source, output)
    (output / "private.log").write_text("must not upload this")
    with pytest.raises(ValueError, match="Unlisted"):
        verify_release(output)
    (output / "private.log").unlink()
    with (output / "model.safetensors").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_release(output)


def test_moved_release_generates_local_workflow_without_changing_bundle(release_source, tmp_path):
    old = tmp_path / "release"
    prepare(release_source, old)
    moved = tmp_path / "moved"
    old.rename(moved)
    graph = release_workflow(
        moved, tmp_path / "workflow.json", python="/some/venv/bin/python", evaluation=True
    )
    assert graph["nodes"][0]["parameters"]["config"]["kwargs"]["definition"] == str(
        moved / "environment.json"
    )
    assert graph["nodes"][3]["parameters"]["seeds"] == [0, 1]
    verify_release(moved)
    with pytest.raises(ValueError, match="outside"):
        release_workflow(moved, moved / "workflow.json")


def test_unknown_physical_outcomes_remain_unknown(release_source):
    report = read_json(release_source[1])
    report["trials"][1]["success"] = None
    write_json(release_source[1], report)
    normalized = normalize_evidence(
        release_source[1], source_checkpoint_sha256=report["checkpoint_sha256"]
    )
    assert normalized["metrics"]["unknown_outcomes"] == 1
    assert normalized["metrics"]["known_outcomes"] == 1
    assert wilson_interval(0, 0) is None
    lo, hi = wilson_interval(19, 20)
    assert 0.76 < lo < 0.77 and 0.99 < hi < 1
