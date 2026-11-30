import copy

import pytest

from robopolicy.artifacts import write_json
from robopolicy.finetune import check_lerobot_contract, check_robomimic_contract, lineage


def test_lerobot_rejects_same_size_different_joint_semantics(tmp_path):
    source = {
        "robot_type": "so100",
        "fps": 30,
        "features": {"action": {"shape": [1], "dtype": "float32", "names": ["shoulder"]}},
    }
    write_json(tmp_path / "external-checkpoint.json", {"policy_type": "act", "dataset": source})
    write_json(tmp_path / "config.json", {"type": "act", "chunk_size": 20})
    check_lerobot_contract(tmp_path, source, {"type": "act", "chunk_size": 20})
    changed = copy.deepcopy(source)
    changed["features"]["action"]["names"] = ["gripper"]
    with pytest.raises(ValueError, match="features"):
        check_lerobot_contract(tmp_path, changed, {"type": "act"})
    with pytest.raises(ValueError, match="chunk_size"):
        check_lerobot_contract(tmp_path, source, {"type": "act", "chunk_size": 10})


def test_robomimic_requires_native_controller_but_resets_schedule():
    import json

    config = {
        "algo_name": "bc",
        "algo": {"optim_params": {"policy": {"num_epochs": 1}}},
        "observation": {},
        "train": {},
    }
    env = {"env_name": "Lift", "env_kwargs": {"controller": "world"}}
    native = {"config": json.dumps(config), "env_metadata": {**env, "lang": "dummy"}}
    config["algo"]["optim_params"]["policy"]["num_epochs"] = 2
    check_robomimic_contract(native, env, config)
    with pytest.raises(ValueError, match="controller"):
        check_robomimic_contract(native, {**env, "env_kwargs": {"controller": "tool"}}, config)


def test_lineage_never_copies_parent_host_path():
    assert lineage({"initialization": {"path": "/private/model", "weights_sha256": "abc"}}) == {
        "weights_sha256": "abc"
    }
