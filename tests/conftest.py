import os
import sys

import pytest

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    pytest.importorskip("mujoco")
    pytest.importorskip("robogogogo")
    from robopolicy.benchmark import collect

    root = tmp_path_factory.mktemp("reference") / "data"
    collect(root, train_layouts=3, validation_layouts=1)
    return root


@pytest.fixture(scope="session")
def checkpoint(dataset, tmp_path_factory):
    from robopolicy.train import train

    return train(
        dataset,
        tmp_path_factory.mktemp("training") / "run",
        steps=4,
        batch_size=8,
        device="cpu",
        checkpoint_every=2,
    )


@pytest.fixture
def release_source(tmp_path):
    import json

    import torch

    from robopolicy.artifacts import sha256, write_json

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
