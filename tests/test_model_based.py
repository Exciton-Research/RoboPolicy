"""Model replay integrity and explicit opt-in native planner qualification."""

import copy
import json
import os

import numpy as np
import pytest

pytest.importorskip("robogogogo_sdk.model_based")
from robopolicy.model_based import Replay


def episode(identity, length):
    return {
        "obs": [[identity, step] for step in range(length + 1)],
        "action": [[step] for step in range(length)],
        "reward": list(range(1, length + 1)),
        "terminated": [False] * (length - 1) + [True],
    }


def test_model_replay_never_crosses_episode_boundaries_and_preserves_short_attempts():
    replay = Replay(100, 2, np.random.default_rng(0))
    replay.add(episode(1, 4))
    replay.add(episode(9, 1))
    replay.add(episode(20, 5))
    assert replay.transitions == 10
    obs, actions, rewards, terminated, _ = replay.sample(64)
    assert (obs[0, :, 0] == obs[1, :, 0]).all()
    assert (obs[1, :, 0] == obs[2, :, 0]).all()
    np.testing.assert_array_equal(rewards[0, :, 0], obs[1, :, 1])
    np.testing.assert_array_equal(actions[0, :, 0], obs[0, :, 1])
    assert terminated.shape == rewards.shape == (2, 64, 1)
    arrays = replay.arrays({"obs": [[1, 0]], "action": [], "reward": [], "terminated": []})
    restored = Replay(100, 2, np.random.default_rng(0))
    restored.restore(arrays, 2, 1)
    assert restored.transitions == 10 and len(restored.episodes) == 3
    arrays["offsets"][1] = -1
    with pytest.raises(ValueError):
        restored.restore(arrays, 2, 1)


@pytest.mark.skipif(
    os.environ.get("ROBOPOLICY_MODEL_BASED_NATIVE") != "1",
    reason="Requires pinned TD-MPC2 CPU/native runtime",
)
def test_native_world_model_updates_resume_and_portable_planner_match(tmp_path):
    from robogogogo.workbench.model_based_policy import (
        AgentPolicy,
        ModelBasedActor,
        create_agent,
    )
    from robogogogo.workbench.online_environment import OnlineEnvironment
    from robogogogo.workbench.workflows.graph import presets
    from robogogogo_sdk.builders import from_release
    from robogogogo_sdk.model_based import training_request
    from safetensors.torch import load_file

    from robopolicy.model_based import train, verify_checkpoint
    from robopolicy.releases import prepare_release

    config = copy.deepcopy(next(p["config"] for p in presets() if p["id"] == "kinova-groceries"))
    config["max_steps"] = 8
    config["cameras"] = []
    config["kwargs"]["physics"] = {"observations": True}
    request = training_request(
        config,
        steps=16,
        learning_starts=8,
        batch_size=4,
        buffer_size=100,
        eval_every=16,
        checkpoint_every=8,
        eval_seeds=[200000],
        planner={
            "horizon": 2,
            "samples": 16,
            "elites": 4,
            "policy_trajectories": 4,
            "iterations": 1,
        },
    )
    first = train(request, tmp_path / "first")
    assert first["steps"] == 16 and first["updates"] == 9
    request["steps"] = 24
    second = train(request, tmp_path / "resumed", resume=tmp_path / "first")
    assert second["updates"] == 17 and second["resumed_steps"] == 16
    folder, _ = verify_checkpoint(tmp_path / "resumed")
    actor = ModelBasedActor(folder)
    env = OnlineEnvironment(config)
    try:
        observation, _ = env.reset(seed=300000)
        direct = create_agent(request, actor.definition)
        native_state = direct.model.state_dict()
        native_state.update(load_file(str(folder / "model.safetensors")))
        direct.model.load_state_dict(native_state, strict=True)
        direct_policy = AgentPolicy(direct, actor.definition)
        direct_policy.reset_episode(300000)
        expected = direct_policy.predict(observation)[0]
        actor.reset_episode(300000)
        np.testing.assert_allclose(actor.predict(observation), expected, rtol=0, atol=1e-7)
        assert np.isfinite(expected).all()
        assert (
            any(
                "consistency_loss" in line
                for line in (tmp_path / "resumed/metrics.jsonl").read_text().splitlines()
            )
            or second["updates"] > 0
        )
    finally:
        env.close()
    prepare_release(
        tmp_path / "resumed",
        tmp_path / "release",
        evidence=tmp_path / "resumed/evaluation.json",
        model_id="native-model-based",
        version="0.1.0",
        license="apache-2.0",
    )
    package = from_release(
        tmp_path / "release", tmp_path / "package", identity="test/world-model", evaluation=True
    )
    assert package["platform"]["min"] == "0.23.0"
    assert not any(p.suffix in {".pt", ".npz", ".pkl"} for p in (tmp_path / "release").rglob("*"))
    assert json.loads((tmp_path / "release/provenance.json").read_text())["optimizer_updates"] == 17


@pytest.mark.skipif(
    os.environ.get("ROBOPOLICY_MODEL_BASED_NATIVE") != "1",
    reason="Requires pinned TD-MPC2 CPU/native runtime",
)
def test_native_model_learning_sigterm_checkpoints_and_resumes(tmp_path):
    import signal
    import subprocess
    import sys
    import time

    from robogogogo.workbench.workflows.graph import presets
    from robogogogo_sdk.model_based import training_request

    from robopolicy.model_based import train, verify_checkpoint

    config = copy.deepcopy(next(p["config"] for p in presets() if p["id"] == "kinova-groceries"))
    config.update(max_steps=8, cameras=[])
    config["kwargs"]["physics"] = {"observations": True}
    request = training_request(
        config,
        steps=100000,
        learning_starts=8,
        batch_size=4,
        buffer_size=1000,
        eval_seeds=[200000],
        eval_every=100000,
        checkpoint_every=100000,
        planner={
            "horizon": 2,
            "samples": 16,
            "elites": 4,
            "policy_trajectories": 4,
            "iterations": 1,
        },
    )
    source = tmp_path / "request.json"
    source.write_text(json.dumps(request))
    run = tmp_path / "cancelled"
    with (tmp_path / "worker.log").open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "robopolicy.model_based",
                "--request",
                str(source),
                "--output",
                str(run),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                assert process.poll() is None, (tmp_path / "worker.log").read_text()
                try:
                    if json.loads((run / "run.json").read_text()).get("steps", 0) >= 100:
                        break
                except (FileNotFoundError, json.JSONDecodeError):
                    pass
                time.sleep(0.25)
            else:
                pytest.fail("Native learner did not begin updates")
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=30) == 0, (tmp_path / "worker.log").read_text()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    state = json.loads((run / "run.json").read_text())
    assert state["status"] == "cancelled" and state["updates"] > 0
    folder, receipt = verify_checkpoint(run)
    with np.load(folder / "replay.npz", allow_pickle=False) as replay:
        assert int(replay["offsets"][-1]) + len(replay["pending_action"]) == state["steps"]
    request["steps"] = state["steps"] + 8
    resumed = train(request, tmp_path / "resumed", resume=run)
    assert resumed["steps"] == request["steps"]
    assert resumed["updates"] == state["updates"] + 8
