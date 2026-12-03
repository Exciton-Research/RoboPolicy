"""Online checkpoint integrity and opt-in native learner/inference integration."""

import copy
import os

import numpy as np
import pytest

pytest.importorskip("robogogogo_sdk.online")
from robogogogo_sdk.online import training_request

from robopolicy.artifacts import read_json, sha256, write_json
from robopolicy.online import verify_checkpoint


def test_online_resume_rejects_modified_inventory_before_deserialization(tmp_path):
    required = {
        "model.safetensors",
        "policy.safetensors",
        "optimizers.pt",
        "replay.npz",
        "request.json",
        "environment.json",
        "normalization.json",
        "actor.json",
        "state.json",
        "rng.safetensors",
    }
    for name in required:
        (tmp_path / name).write_bytes(b"synthetic integrity fixture")
    write_json(
        tmp_path / "checkpoint.json",
        {
            "schema": "robopolicy-online-checkpoint-v1",
            "files": {name: sha256(tmp_path / name) for name in required},
        },
    )
    verify_checkpoint(tmp_path)
    (tmp_path / "replay.npz").write_bytes(b"changed replay data")
    with pytest.raises(ValueError, match="replay.npz"):
        verify_checkpoint(tmp_path)


@pytest.mark.skipif(
    os.environ.get("ROBOPOLICY_ONLINE_NATIVE") != "1",
    reason="Requires pinned online runtime and native simulators",
)
def test_native_online_resume_and_safe_actor_match_native_sac(tmp_path):
    from robogogogo.workbench.sac_policy import SACActor, normalize, spaces
    from robogogogo.workbench.workflows.graph import presets
    from robogogogo_sdk.builders import from_release
    from safetensors.torch import load_file
    from stable_baselines3.sac.policies import SACPolicy

    from robopolicy.online import train
    from robopolicy.releases import prepare_release

    config = copy.deepcopy(
        next(p["config"] for p in presets() if p["config"].get("robots") == ["Kinova3"])
    )
    config["max_steps"] = 4
    request = training_request(
        config,
        steps=16,
        workers=1,
        learning_starts=0,
        batch_size=4,
        buffer_size=200,
        net_arch=[16, 16],
        eval_every=16,
        checkpoint_every=8,
        eval_seeds=[200000],
    )
    train(request, tmp_path / "first")
    original, _ = verify_checkpoint(tmp_path / "first")
    source = read_json(original / "state.json")
    assert source["updates"] == 16 and source["buffer_pos"] == 16
    actor = SACActor(original)
    obs, action = spaces(actor.definition)
    reference = SACPolicy(obs, action, lambda _: 0.0003, net_arch=request["net_arch"])
    reference.load_state_dict(load_file(str(original / "policy.safetensors")), strict=True)
    reference.eval()
    for value in [np.zeros(obs.shape, np.float32), np.ones(obs.shape, np.float32)]:
        actual = actor.predict(value)
        expected, _ = reference.predict(normalize(value, actor.normalization), deterministic=True)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
    original_hash = sha256(original / "policy.safetensors")
    request["steps"] = 32
    train(request, tmp_path / "resumed", resume=tmp_path / "first")
    resumed, _ = verify_checkpoint(tmp_path / "resumed")
    state = read_json(resumed / "state.json")
    assert state["updates"] == 32 and state["buffer_pos"] == 32
    assert sha256(original / "policy.safetensors") == original_hash
    prepare_release(
        tmp_path / "resumed",
        tmp_path / "release",
        evidence=tmp_path / "resumed/evaluation.json",
        model_id="online-native",
        version="0.1.0",
        license="apache-2.0",
    )
    package = from_release(
        tmp_path / "release", tmp_path / "package", identity="test/online-native", evaluation=True
    )
    assert package["platform"]["min"] == "0.22.0"
    assert not any(p.suffix in {".pt", ".npz", ".pkl"} for p in (tmp_path / "release").rglob("*"))
    assert read_json(tmp_path / "release/results/evaluation.json")["metrics"]["trials"] == 1


@pytest.mark.skipif(
    os.environ.get("ROBOPOLICY_ONLINE_NATIVE") != "1", reason="Requires native goal environment"
)
def test_native_goal_rewards_can_be_recomputed_for_hindsight():
    from robogogogo.workbench.online_environment import OnlineEnvironment

    config = {
        "backend": "gym-robotics",
        "task": "FetchPush-v4",
        "robots": ["Fetch"],
        "instruction": "Push the object.",
        "control_hz": 25,
        "max_steps": 60,
        "cameras": [],
        "kwargs": {},
    }
    env = OnlineEnvironment(config)
    try:
        obs, _ = env.reset(seed=200000)
        achieved = np.stack([obs["achieved_goal"], obs["achieved_goal"]])
        assert np.array_equal(env.compute_reward(achieved, achieved, [{}, {}]), np.zeros(2))
        result = env.step(np.zeros(env.action_space.shape, np.float32))
        expected = env.compute_reward(result[0]["achieved_goal"], result[0]["desired_goal"], {})
        assert float(expected) == result[1]
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("ROBOPOLICY_ONLINE_NATIVE") != "1",
    reason="Requires pinned online runtime and native simulator subprocess",
)
def test_native_sigterm_stops_after_complete_replay_transition(tmp_path):
    import signal
    import subprocess
    import sys
    import time

    from robogogogo.workbench.workflows.graph import presets

    from robopolicy.online import load_checkpoint, train

    config = copy.deepcopy(next(p["config"] for p in presets() if p["id"] == "kinova-groceries"))
    config["max_steps"] = 4
    request = training_request(
        config,
        steps=100000,
        workers=1,
        learning_starts=0,
        batch_size=4,
        buffer_size=200,
        net_arch=[16, 16],
        eval_every=100000,
        checkpoint_every=100000,
        eval_seeds=[200000],
    )
    write_json(tmp_path / "request.json", request)
    work = tmp_path / "stopped"
    with (tmp_path / "worker.log").open("wb") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "robopolicy.online",
                "--request",
                str(tmp_path / "request.json"),
                "--output",
                str(work),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"},
        )
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if (work / "run.json").is_file():
                    state = read_json(work / "run.json")
                    if state["status"] == "running" and state["steps"] > 0:
                        break
                assert process.poll() is None, (tmp_path / "worker.log").read_text()
                time.sleep(0.05)
            else:
                pytest.fail("Native learner did not reach its first transition")
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=20) == 0, (tmp_path / "worker.log").read_text()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    stopped = read_json(work / "run.json")
    assert stopped["status"] == "cancelled"
    assert 0 < stopped["steps"] < request["steps"]
    checkpoint, _ = verify_checkpoint(work)
    saved = read_json(checkpoint / "state.json")
    assert saved["steps"] == stopped["steps"]
    assert saved["buffer_pos"] == saved["steps"] % saved["buffer_size"]
    changed = read_json(checkpoint / "environment.json")
    changed["contract_sha256"] = "0" * 64
    request["steps"] = saved["steps"] + 8
    with pytest.raises(ValueError, match="Native environment contract changed"):
        load_checkpoint(work, None, None, request, definition=changed)
    train(request, tmp_path / "resumed-stop", resume=work)
    result = read_json(tmp_path / "resumed-stop/run.json")
    assert result["status"] == "completed" and result["resumed_steps"] == saved["steps"]


@pytest.mark.skipif(
    os.environ.get("ROBOPOLICY_ONLINE_NATIVE") != "1",
    reason="Requires every native scene in the qualified online runtime",
)
def test_every_offered_online_scene_resets_and_steps_with_native_contract():
    from robogogogo.workbench.online_environment import OnlineEnvironment
    from robogogogo.workbench.workflows.graph import presets
    from robogogogo_sdk.online import validate_definition

    for preset in presets():
        config = preset["config"]
        if config["backend"] not in {"robosuite", "gym-robotics"} or config.get("kwargs", {}).get(
            "policy_profile"
        ):
            continue
        env = OnlineEnvironment(config)
        try:
            validate_definition(env.definition())
            observation, _ = env.reset(seed=99980)
            result = env.step(np.zeros(env.action_space.shape, np.float32))
            assert np.isfinite(result[1]), preset["id"]
            if env.goal:
                reward = env.compute_reward(
                    observation["achieved_goal"], observation["achieved_goal"], {}
                )
                assert np.isfinite(reward).all(), preset["id"]
        finally:
            env.close()


@pytest.mark.skipif(
    os.environ.get("ROBOPOLICY_ONLINE_NATIVE") != "1",
    reason="Requires native simulator RNG isolation",
)
def test_single_worker_native_reset_and_step_preserve_learner_rng():
    from robogogogo.workbench.online_environment import OnlineEnvironment
    from robogogogo.workbench.workflows.graph import presets

    config = next(p["config"] for p in presets() if p["id"] == "kinova-groceries")
    learner_state = np.random.get_state()
    expected = np.random.random(16)
    np.random.set_state(learner_state)
    env = OnlineEnvironment(config)
    try:
        first, _ = env.reset(seed=123)
        env.step(np.zeros(env.action_space.shape, np.float32))
        repeated, _ = env.reset(seed=123)
        np.testing.assert_allclose(first, repeated, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(np.random.random(16), expected)
    finally:
        env.close()
        np.random.set_state(learner_state)
