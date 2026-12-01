import json
import sys

import numpy as np
import pytest

from robopolicy.__main__ import main
from robopolicy.artifacts import sha256, write_json
from robopolicy.robomimic_backend import validate_reward_data
from robopolicy.training import (
    code_identity,
    recipe_identity,
    resolve_device,
    train_policy,
)
from robopolicy.upstream import load_recipe, train_upstream


def test_catalog_is_available_without_training_framework_imports(capsys):
    before = set(sys.modules)
    assert main(["policies"]) == 0
    catalog = json.loads(capsys.readouterr().out)
    assert {row["family"] for row in catalog["recipes"]} == {
        "action-chunking",
        "diffusion",
        "feed-forward-bc",
        "recurrent-bc",
        "offline-rl",
        "vla",
    }
    assert all(
        row["language_conditioned"] is (row["id"] == "smolvla-so100") for row in catalog["recipes"]
    )
    assert catalog["reference_example"]["language_conditioned"] is True
    assert all(row["status"] != "implemented" for row in catalog["future_integrations"])
    assert not any(
        name.split(".")[0] in {"lerobot", "robomimic", "mujoco"}
        for name in set(sys.modules) - before
    )


def test_device_choice_is_explicit_and_auto_can_fall_back():
    assert resolve_device(None, "cuda", cuda_available=False) == "cpu"
    assert resolve_device("auto", "cpu", cuda_available=True) == "cuda"
    assert resolve_device("cpu", "cuda", cuda_available=True) == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        resolve_device("cuda", "cpu", cuda_available=False)


def test_dry_run_verifies_data_and_records_options_without_creating_output(tmp_path):
    data = tmp_path / "source/data"
    data.mkdir(parents=True)
    (data / "test").write_bytes(b"verified data")
    write_json(
        data.parent / "dataset-source.json",
        {
            "format": "lerobot",
            "complete": True,
            "metadata_only": False,
            "repo_id": "lerobot/svla_so100_pickplace",
            "revision": "a" * 40,
            "downloaded_files": {"test": sha256(data / "test")},
        },
    )
    output = tmp_path / "new/run"
    plan = train_upstream(
        "diffusion-so100",
        data.parent,
        output,
        steps=2,
        batch_size=1,
        seed=7,
        device="cpu",
        dry_run=True,
    )
    assert not output.parent.exists()
    request = plan["request"]
    assert request["overrides"] == {"steps": 2, "batch_size": 1, "seed": 7, "device": "cpu"}
    assert request["recipe_sha256"] == recipe_identity(load_recipe("diffusion-so100"))
    assert len(request["training_code"]["source_sha256"]) == 64
    (data / "test").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        train_upstream("diffusion-so100", data.parent, output, dry_run=True)


@pytest.mark.parametrize("seed", [-1, True, 2**32])
def test_invalid_seed_fails_before_dataset_access(seed, tmp_path):
    with pytest.raises(ValueError, match="seed"):
        train_upstream("act-so100", tmp_path, tmp_path / "run", seed=seed)


def test_code_and_recipe_identities_are_stable_and_sensitive():
    assert code_identity() == code_identity()
    recipe = load_recipe("iql-lift")
    original = recipe_identity(recipe)
    assert recipe_identity(dict(reversed(list(recipe.items())))) == original
    recipe["steps"] += 1
    assert recipe_identity(recipe) != original


def test_unified_train_routes_native_and_preserves_goalbc_defaults(monkeypatch):
    import robopolicy.train
    import robopolicy.upstream

    monkeypatch.setattr(robopolicy.upstream, "train_upstream", lambda *a, **kw: (a, kw))
    args, options = train_policy(recipe="iql-lift", dataset="data", output="run", seed=9)
    assert args == ("iql-lift",)
    assert options["seed"] == 9
    monkeypatch.setattr(robopolicy.train, "train", lambda **kw: kw)
    options = train_policy(dataset="data", output="run", steps=None, seed=None)
    assert options["steps"] == 20000 and options["seed"] == 0
    with pytest.raises(ValueError, match="GoalBC option"):
        train_policy(recipe="iql-lift", learning_rate=0.1)
    with pytest.raises(ValueError, match="native training recipe"):
        train_policy(dry_run=True)


def test_offline_rl_requires_aligned_native_rewards_and_terminals():
    group = {
        "actions": np.zeros((3, 2)),
        "rewards": np.array([0, 0, 1]),
        "dones": np.array([0, 0, 1]),
    }
    data = {"data/demo_0": group}
    validate_reward_data(data, ["demo_0"])
    group["rewards"] = np.array([0, np.nan, 1])
    with pytest.raises(ValueError, match="finite rewards"):
        validate_reward_data(data, ["demo_0"])
    group["rewards"] = np.zeros(3)
    group["dones"] = np.zeros(2)
    with pytest.raises(ValueError, match="aligned finite dones"):
        validate_reward_data(data, ["demo_0"])
    del group["dones"]
    with pytest.raises(ValueError, match="native dones"):
        validate_reward_data(data, ["demo_0"])


def test_invalid_native_dataset_config_has_clear_error(tmp_path):
    recipe = load_recipe("act-so100")
    recipe["config"]["dataset"] = None
    path = tmp_path / "recipe.json"
    write_json(path, recipe)
    with pytest.raises(ValueError, match="held-out"):
        load_recipe(path)
