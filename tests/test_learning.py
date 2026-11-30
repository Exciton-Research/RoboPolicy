import copy
import json
import shutil

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

pytest.importorskip("robogogogo")
pytest.importorskip("mujoco")

from robopolicy.artifacts import read_json, relative_file, verify_artifact, write_json
from robopolicy.benchmark import (
    GOALS,
    dataset_manifest,
    make_environment,
    observation_hash,
    teacher_action,
)
from robopolicy.data import load_frames, tokenize
from robopolicy.policy import Policy
from robopolicy.train import train


def test_real_physics_has_identical_inputs_and_different_goal_evaluators():
    environment = make_environment()
    try:
        hashes = []
        for color, goal in GOALS.items():
            observation = environment.reset(42)
            environment.configure_episode_goal(goal)
            hashes.append(observation_hash(observation))
            assert environment.spec.config.instruction == goal
            assert environment.spec.config.kwargs["target_color"] == color
            assert len(observation.state) == 6  # Robot only, no object pose or goal bit.
            start = observation.state.copy()
            for _ in range(80):
                action = teacher_action(observation, environment.env.unwrapped.info())
                result = environment.step(action)
                observation = result.observation
                if result.terminated:
                    break
            assert result.success is True
            assert environment.env.unwrapped.info()["reached_color"] == color
            assert np.linalg.norm(start[-2:] - observation.state[-2:]) > 0.1
        assert hashes[0] == hashes[1]
        environment.reset(42)
        # A reset after changing the goal must not restore stale constructor text.
        assert environment.spec.config.instruction == GOALS["blue"]
        environment.configure_episode_goal("Pick up a plate")
        assert environment.spec.config.instruction == GOALS["blue"]
    finally:
        environment.close()


def test_wrong_target_is_failure():
    environment = make_environment("red")
    try:
        observation = environment.reset(6)
        for _ in range(80):
            info = environment.env.unwrapped.info()
            action = teacher_action(observation, {"target_xy": info["object_xy"]["blue"]})
            result = environment.step(action)
            observation = result.observation
            if result.terminated:
                break
        assert result.terminated and result.success is False
    finally:
        environment.close()


def test_dataset_integrity_and_layout_split(dataset, tmp_path):
    frames, processor, manifest = load_frames(dataset, split="train")
    assert len(frames["rgb"]) > 6
    red, blue = (tokenize(text, processor) for text in GOALS.values())
    assert not np.array_equal(red, blue)
    with pytest.raises(ValueError, match="outside"):
        tokenize("Pick up a plate", processor)
    copied = tmp_path / "data"
    shutil.copytree(dataset, copied)
    index = copy.deepcopy(manifest)
    index["episodes"][-1]["layout_seed"] = 0
    write_json(copied / "dataset.json", index)
    with pytest.raises(ValueError, match="disjoint"):
        dataset_manifest(copied)
    index = copy.deepcopy(manifest)
    index["episodes"][0]["instruction"] = GOALS["blue"]
    write_json(copied / "dataset.json", index)
    with pytest.raises(ValueError, match="relabelled"):
        load_frames(copied, split="train")
    write_json(copied / "dataset.json", manifest)
    episode = copied / manifest["episodes"][0]["path"]
    with episode.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        load_frames(copied, split="train")


def test_resume_reproduces_uninterrupted_training(dataset, checkpoint, tmp_path):
    uninterrupted = train(dataset, tmp_path / "full", steps=8, batch_size=8, device="cpu")
    resumed = train(
        dataset, tmp_path / "resume", steps=8, batch_size=8, device="cpu", resume=checkpoint
    )
    a, b = (load_file(str(folder / "model.safetensors")) for folder in (uninterrupted, resumed))
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    assert read_json(tmp_path / "resume/checkpoints/latest.json")["step"] == 8


def test_safe_artifacts_and_contract_rejection(checkpoint, tmp_path):
    policy = Policy(checkpoint)
    environment = make_environment()
    try:
        observation = environment.reset(999)
        spec = environment.spec.to_dict()
        policy.validate_environment(spec)
        spec["action_semantics"]["frame"] = "wrong-frame"
        with pytest.raises(ValueError, match="differ"):
            policy.validate_environment(spec)
        actions = [
            policy.predict(rgb=observation.images["scene"], state=observation.state, instruction=g)
            for g in GOALS.values()
        ]
        assert not np.array_equal(actions[0], actions[1])
        with pytest.raises(ValueError, match="outside"):
            policy.predict(
                rgb=observation.images["scene"], state=observation.state, instruction="plate"
            )
    finally:
        environment.close()
    copied = tmp_path / "artifact"
    shutil.copytree(checkpoint, copied)
    (copied / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        verify_artifact(copied)
    for name in ("../outside", "/tmp/absolute", "a\\b"):
        with pytest.raises(ValueError):
            relative_file(tmp_path, name)


def test_process_bridge_and_workflow(checkpoint, tmp_path):
    import sys

    from robogogogo.workbench.policies import ProcessPolicy

    from robopolicy.bridge import export_workflow

    environment = make_environment("blue")
    try:
        observation = environment.reset(17)
        model = Policy(checkpoint)
        command = [sys.executable, "-m", "robopolicy", "serve", "--checkpoint", str(checkpoint)]
        process = ProcessPolicy(command, environment.spec, seed=17, timeout=30)
        try:
            action = process.act(observation, instruction=GOALS["blue"])
            expected = model.predict(
                rgb=observation.images["scene"], state=observation.state, instruction=GOALS["blue"]
            )
            np.testing.assert_allclose(action, expected, atol=1e-6)
            assert process.metadata["uses_privileged_state"] is False
        finally:
            process.close()
        graph = export_workflow(checkpoint, tmp_path / "workflow.json", color="blue")
        assert json.loads((tmp_path / "workflow.json").read_text()) == graph
        assert graph["nodes"][1]["parameters"]["text"] == GOALS["blue"]
        command = graph["nodes"][2]["parameters"]["command"]
        assert command[0] == sys.executable
    finally:
        environment.close()


def test_evaluation_rejects_seen_seeds(checkpoint, tmp_path):
    from robopolicy.evaluate import evaluate

    with pytest.raises(ValueError, match="overlap"):
        evaluate(checkpoint, tmp_path / "seen", layouts=1, seed_start=0)
    assert not (tmp_path / "seen").exists()
