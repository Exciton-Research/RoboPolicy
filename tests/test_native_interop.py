import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

from robopolicy.artifacts import sha256, write_json
from robopolicy.interop import export_native_workflow
from robopolicy.native_policy import NativePolicy
from robopolicy.robomimic_backend import load_native_checkpoint, verified_checkpoint


def artifact_fixture(root):
    root.mkdir()
    (root / "model.pth").write_bytes(b"not loaded during workflow export")
    definition = {
        "schema": "robopolicy-robomimic-environment-v1",
        "env_metadata": {"env_kwargs": {"robots": ["Sawyer"], "control_freq": 20}},
        "observation_modalities": {"low_dim": ["robot0.q"], "rgb": []},
        "instruction": "Native task",
    }
    write_json(root / "environment.json", definition)
    metadata = {
        "format": "robomimic-native",
        "checkpoint": "model.pth",
        "checkpoint_sha256": sha256(root / "model.pth"),
        "environment": "environment.json",
        "environment_sha256": sha256(root / "environment.json"),
        "policy_type": "External BC",
    }
    write_json(root / "external-checkpoint.json", metadata)


def test_export_preserves_embodiment_and_interpreter(tmp_path):
    root = tmp_path / "artifact"
    artifact_fixture(root)
    interpreter = tmp_path / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to("/usr/bin/python3")
    graph = export_native_workflow(root, tmp_path / "workflow.json", python=str(interpreter))
    assert graph["nodes"][0]["parameters"]["config"]["robots"] == ["Sawyer"]
    assert graph["nodes"][2]["parameters"]["command"][0] == str(interpreter)
    assert graph["nodes"][3]["parameters"]["steps"] == 400
    (root / "model.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verified_checkpoint(root)


def test_native_rgb_is_not_preprocessed_twice():
    policy = NativePolicy.__new__(NativePolicy)
    policy.ready, policy.torch = True, torch
    policy.state_keys, policy.rgb_keys = ["robot.q"], ["top"]
    policy.shapes = {"robot.q": [2], "top": [3, 32, 32]}
    policy.definition = {"shape_metadata": {"ac_dim": 2}}
    received = {}

    def predict(ob):
        received.update(ob)
        return np.array([2.0, -2.0])

    policy.policy = predict
    pixels = np.full((32, 32, 3), [10, 80, 200], dtype=np.uint8)
    encoded = io.BytesIO()
    Image.fromarray(pixels).save(encoded, format="PNG")
    action = policy.act(
        {
            "state": [0.3, 0.5],
            "images": {
                "top": {"encoding": "png", "data": base64.b64encode(encoded.getvalue()).decode()}
            },
        }
    )
    np.testing.assert_array_equal(received["top"], pixels)
    assert received["top"].dtype == np.uint8
    assert action == [1.0, -1.0]


def test_environment_definition_change_is_rejected(tmp_path):
    root = tmp_path / "artifact"
    artifact_fixture(root)
    (root / "environment.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        verified_checkpoint(root)


def test_native_import_never_falls_back_to_executable_pickle(tmp_path):
    import pickle

    class Executable:
        def __reduce__(self):
            return eval, ("1 + 1",)

    checkpoint = tmp_path / "unsafe.pth"
    torch.save(Executable(), checkpoint)
    with pytest.raises(pickle.UnpicklingError):
        load_native_checkpoint(checkpoint)


def test_workflow_keeps_evaluated_budget_and_rejects_protocol_changes(release_source, tmp_path):
    from robopolicy.artifacts import read_json

    root, path = release_source
    report = read_json(path)
    report["step_cap"] = 73
    report["trials"][1]["steps"] = 73
    report["environment_sha256"] = read_json(root / "external-checkpoint.json")[
        "environment_sha256"
    ]
    write_json(path, report)
    graph = export_native_workflow(root, tmp_path / "workflow.json", evaluation=path)
    assert graph["nodes"][3]["parameters"] == {"steps": 73, "seeds": [0, 1]}
    config = graph["nodes"][0]["parameters"]["config"]
    assert config["max_steps"] == config["kwargs"]["max_steps"] == 73
    for override in ({"steps": 400}, {"seeds": [5]}, {"seeds": [1, 0]}):
        with pytest.raises(ValueError, match="evaluated protocol"):
            export_native_workflow(root, tmp_path / "invalid.json", evaluation=path, **override)
        assert not (tmp_path / "invalid.json").exists()
    report["environment_sha256"] = "f" * 64
    write_json(path, report)
    with pytest.raises(ValueError, match="different environment"):
        export_native_workflow(root, tmp_path / "invalid.json", evaluation=path)


@pytest.mark.parametrize(
    "options", [{"seeds": []}, {"seeds": [1, 1]}, {"seeds": [-1]}, {"steps": 0}, {"steps": True}]
)
def test_workflow_rejects_invalid_evaluation_conditions(tmp_path, options):
    root = tmp_path / "artifact"
    artifact_fixture(root)
    with pytest.raises(ValueError, match="distinct nonnegative"):
        export_native_workflow(root, tmp_path / "invalid.json", **options)
    assert not (tmp_path / "invalid.json").exists()


def test_native_evaluation_retains_failed_seed_and_environment_identity(
    release_source, tmp_path, monkeypatch
):
    import sys
    import types

    from robopolicy.artifacts import read_json
    from robopolicy.results import normalize_evidence
    from robopolicy.robomimic_backend import evaluate

    root, _ = release_source
    closed = []

    class Native:
        def __init__(self):
            self.env = types.SimpleNamespace(
                action_spec=(np.array([-1.0, -1.0]), np.array([1.0, 1.0])),
                close=lambda: closed.append(True),
            )

        def reset(self):
            return {}

        def get_state(self):
            return {"states": np.zeros(2)}

        def step(self, action):
            return {}, 1.0, False, {}

        def is_success(self):
            return {"task": True}

    calls = []

    def make_env(**kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("injected reset failure")
        return Native(), None

    class Policy:
        def start_episode(self):
            pass

        def __call__(self, **kwargs):
            return np.zeros(2)

    utilities = types.ModuleType("robomimic.utils")
    utilities.file_utils = types.SimpleNamespace(
        policy_from_checkpoint=lambda **kwargs: (Policy(), None), env_from_checkpoint=make_env
    )
    monkeypatch.setitem(sys.modules, "robomimic", types.ModuleType("robomimic"))
    monkeypatch.setitem(sys.modules, "robomimic.utils", utilities)
    result = evaluate(root, tmp_path / "evaluation", seeds=[10, 11, 12], max_steps=73)
    assert result["status"] == "completed_with_errors"
    assert result["successes"] == 2 and result["errors"] == 1
    assert result["success_rate"] == 2 / 3
    assert result["known_outcome_success_rate"] == 1
    assert len(closed) == 2
    assert result["trials"][1]["success"] is None
    assert "injected reset failure" in result["trials"][1]["error"]
    path = tmp_path / "evaluation/evaluation.json"
    assert read_json(path) == result
    normalized = normalize_evidence(
        path,
        source_checkpoint_sha256=result["checkpoint_sha256"],
        environment_sha256=result["environment_sha256"],
    )
    assert normalized["metrics"]["errors"] == 1
    assert normalized["trials"][1]["error"] == result["trials"][1]["error"]
    result["status"] = "running"
    write_json(path, result)
    with pytest.raises(ValueError, match="incomplete"):
        normalize_evidence(path, source_checkpoint_sha256=result["checkpoint_sha256"])
