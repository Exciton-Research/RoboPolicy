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
