"""Native TD-MPC2 interaction learning with numeric episode replay and safe checkpoints."""

import argparse
import json
import shutil
import signal
import tempfile
import time
from pathlib import Path

import numpy as np
from robogogogo_sdk.model_based import (
    PROFILE,
    RUNTIME,
    model_config,
    resume_contract,
    validate_request,
)

from .artifacts import read_json, relative_file, sha256, write_json
from .online import checkpoint_folder, evaluate_model, preserve_rng

FILES = {
    "model.safetensors",
    "environment.json",
    "actor.json",
    "normalization.json",
    "optimizers.pt",
    "replay.npz",
    "request.json",
    "state.json",
    "rng.safetensors",
}


def check_runtime():
    from importlib.metadata import version

    for name, expected in RUNTIME.items():
        if version(name).split("+")[0] != expected:
            raise ValueError(f"TD-MPC2 requires {name}=={expected}")


def code_identity():
    import robogogogo._vendor.tdmpc2 as upstream
    import robogogogo.workbench.model_based_policy as adapter
    import robogogogo_sdk.model_based as contract

    from .online import code_identity as shared

    return {
        **shared(),
        "robopolicy.model_based": sha256(__file__),
        "robogogogo.model_based_policy": sha256(adapter.__file__),
        "robogogogo_sdk.model_based": sha256(contract.__file__),
        **{
            f"tdmpc2.{p.relative_to(Path(upstream.__file__).parent).as_posix()}": sha256(p)
            for p in Path(upstream.__file__).parent.rglob("*.py")
        },
    }


class Replay:
    def __init__(self, capacity, horizon, rng):
        self.capacity, self.horizon, self.rng = capacity, horizon, rng
        self.episodes = []

    def add(self, episode):
        if len(episode["action"]) > 0:
            self.episodes.append(
                {
                    key: np.asarray(value, dtype=np.bool_ if key == "terminated" else np.float32)
                    for key, value in episode.items()
                }
            )
        while self.transitions > self.capacity:
            self.episodes.pop(0)

    @property
    def transitions(self):
        return sum(len(e["action"]) for e in self.episodes)

    @property
    def can_sample(self):
        return any(len(e["action"]) >= self.horizon for e in self.episodes)

    def sample(self, batch_size):
        import torch

        sizes = np.array([max(0, len(e["action"]) - self.horizon + 1) for e in self.episodes])
        if not len(sizes) or sizes.sum() <= 0:
            raise ValueError("Replay has no complete model trajectory")
        indices = self.rng.integers(0, int(sizes.sum()), size=batch_size)
        ends = np.cumsum(sizes)
        episode_ids = np.searchsorted(ends, indices, side="right")
        starts = indices - np.concatenate([[0], ends[:-1]])[episode_ids]
        batches = {key: [] for key in ("obs", "action", "reward", "terminated")}
        for identity, start in zip(episode_ids, starts):
            episode = self.episodes[int(identity)]
            for key in batches:
                batches[key].append(
                    episode[key][int(start) : int(start) + self.horizon + (key == "obs")]
                )
        result = {key: torch.from_numpy(np.stack(value, axis=1)) for key, value in batches.items()}
        return (
            result["obs"],
            result["action"],
            result["reward"].unsqueeze(-1),
            result["terminated"].float().unsqueeze(-1),
            None,
        )

    def arrays(self, pending):
        result = {
            "offsets": np.array(
                [0, *np.cumsum([len(e["action"]) for e in self.episodes])], dtype=np.int64
            )
        }
        for key in ("obs", "action", "reward", "terminated"):
            if self.episodes:
                result[key] = np.concatenate([e[key] for e in self.episodes])
            result["pending_" + key] = np.asarray(
                pending[key], dtype=np.bool_ if key == "terminated" else np.float32
            )
        return result

    def restore(self, arrays, state_dim, action_dim):
        offsets = arrays["offsets"]
        if (
            offsets.dtype != np.int64
            or offsets.ndim != 1
            or len(offsets) < 1
            or offsets[0] != 0
            or (np.diff(offsets) <= 0).any()
            or offsets[-1] > self.capacity
        ):
            raise ValueError("Invalid trajectory replay offsets")
        if len(offsets) == 1:
            return
        transitions, episodes = int(offsets[-1]), len(offsets) - 1
        for name, shape, dtype in [
            ("obs", (transitions + episodes, state_dim), np.float32),
            ("action", (transitions, action_dim), np.float32),
            ("reward", (transitions,), np.float32),
            ("terminated", (transitions,), np.bool_),
        ]:
            if (
                arrays[name].shape != shape
                or arrays[name].dtype != dtype
                or not np.isfinite(arrays[name]).all()
            ):
                raise ValueError("Invalid model replay dimensions or values")
        for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            self.add(
                {
                    "obs": arrays["obs"][start + i : end + i + 1],
                    **{key: arrays[key][start:end] for key in ("action", "reward", "terminated")},
                }
            )


def verify_checkpoint(artifact):
    folder = checkpoint_folder(artifact)
    receipt = read_json(folder / "checkpoint.json")
    if (
        receipt.get("schema") != "robopolicy-model-based-checkpoint-v1"
        or set(receipt.get("files", {})) != FILES
    ):
        raise ValueError("Expected a complete native TD-MPC2 checkpoint")
    for name, expected in receipt["files"].items():
        if sha256(relative_file(folder, name)) != expected:
            raise ValueError(f"Model-based checkpoint changed: {name}")
    return folder, receipt


def save_checkpoint(root, agent, replay, pending, request, definition, rng, steps, updates):
    import torch
    from safetensors.torch import save_file

    parent = root / "checkpoints"
    parent.mkdir(exist_ok=True)
    destination = parent / f"step-{steps:09d}-update-{updates:09d}"
    if destination.exists():
        return destination
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=parent) as temporary:
        folder = Path(temporary)
        from robogogogo.workbench.model_based_policy import model_tensors

        save_file(model_tensors(agent), str(folder / "model.safetensors"))
        save_file(
            {
                "torch_rng": torch.get_rng_state(),
                "scale": agent.scale.value.detach().cpu().clone(),
                "percentiles": agent.scale._percentiles.detach().cpu().clone(),
            },
            str(folder / "rng.safetensors"),
        )
        torch.save(
            {"model": agent.optim.state_dict(), "policy": agent.pi_optim.state_dict()},
            folder / "optimizers.pt",
        )
        np.savez(folder / "replay.npz", **replay.arrays(pending))
        write_json(folder / "request.json", request)
        write_json(folder / "environment.json", definition)
        write_json(folder / "normalization.json", {"enabled": False})
        write_json(
            folder / "actor.json",
            {
                "algorithm": "tdmpc2",
                "profile": PROFILE,
                "request": request,
                "model_config": model_config(
                    request,
                    len(definition["environment_spec"]["state_names"]),
                    len(definition["environment_spec"]["action_names"]),
                ),
            },
        )
        write_json(
            folder / "state.json",
            {
                "steps": steps,
                "updates": updates,
                "rng": rng.bit_generator.state,
                "replay_transitions": replay.transitions,
                "resume_scope": "Model/optimizers/replay/RNG restored; simulation restarts and pending trajectory remains recorded but is not reused as a completed episode.",
            },
        )
        receipt = {
            "schema": "robopolicy-model-based-checkpoint-v1",
            "steps": steps,
            "resume_contract": resume_contract(request),
            "files": {p.name: sha256(p) for p in folder.iterdir()},
        }
        write_json(folder / "checkpoint.json", receipt)
        folder.rename(destination)
    write_json(
        root / "latest.json",
        {
            "checkpoint": destination.relative_to(root).as_posix(),
            "sha256": sha256(destination / "checkpoint.json"),
        },
    )
    return destination


def _evaluate(agent, request, definition):
    from robogogogo.workbench.model_based_policy import AgentPolicy, create_agent

    with preserve_rng():
        clone = create_agent(request, definition)
        clone.model.load_state_dict(agent.model.state_dict(), strict=True)
        report = evaluate_model(AgentPolicy(clone, definition), request, definition)
        report["runtime_versions"] = RUNTIME
        return report


def train(request, output, *, resume=None):
    import torch
    from robogogogo.workbench.model_based_policy import create_agent
    from robogogogo.workbench.online_environment import OnlineEnvironment
    from robogogogo.workbench.physics import PhysicsSummary
    from safetensors.torch import load_file

    validate_request(request)
    check_runtime()
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "request.json", request)
    source = code_identity()
    write_json(root / "training-source.json", source)
    cancelled = False

    def stop(signum, frame):
        nonlocal cancelled
        cancelled = True

    previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    env = None
    started = time.time()
    state = {
        "schema": "robopolicy-online-run-v1",
        "algorithm": "tdmpc2",
        "status": "starting",
        "steps": 0,
        "target_steps": request["steps"],
        "started_at": started,
    }
    write_json(root / "run.json", state)
    try:
        rng = np.random.default_rng(request["seed"])
        torch.manual_seed(request["seed"])
        env = OnlineEnvironment(request["environment"])
        definition = {**env.definition(), "profile": PROFILE, "runtime_versions": RUNTIME}
        write_json(root / "environment.json", definition)
        agent = create_agent(request, definition)
        replay = Replay(request["buffer_size"], request["planner"]["horizon"], rng)
        steps, updates = 0, 0
        if resume:
            folder, receipt = verify_checkpoint(resume)
            if receipt["resume_contract"] != resume_contract(request):
                raise ValueError("Resume must preserve learning and environment semantics")
            saved = read_json(folder / "state.json")
            old = read_json(folder / "environment.json")
            if any(
                old[key] != definition[key]
                for key in ("contract_sha256", "profile", "runtime_versions")
            ):
                raise ValueError("Native model-based resume contract changed")
            if request["steps"] <= saved["steps"]:
                raise ValueError("Resume target must exceed checkpoint steps")
            from robogogogo.workbench.model_based_policy import load_model_tensors

            load_model_tensors(agent, load_file(str(folder / "model.safetensors")))
            optimizers = torch.load(folder / "optimizers.pt", map_location="cpu", weights_only=True)
            agent.optim.load_state_dict(optimizers["model"])
            agent.pi_optim.load_state_dict(optimizers["policy"])
            tensors = load_file(str(folder / "rng.safetensors"))
            agent.scale.value.copy_(tensors["scale"])
            agent.scale._percentiles.copy_(tensors["percentiles"])
            with np.load(folder / "replay.npz", allow_pickle=False) as arrays:
                replay.restore(
                    arrays,
                    len(definition["environment_spec"]["state_names"]),
                    len(definition["environment_spec"]["action_names"]),
                )
            rng.bit_generator.state = saved["rng"]
            torch.set_rng_state(tensors["torch_rng"])
            steps, updates = saved["steps"], saved["updates"]
            state.update(
                resumed_steps=steps, resumed_from_sha256=sha256(folder / "checkpoint.json")
            )
        baseline = _evaluate(agent, request, definition)
        write_json(root / "baseline.json", baseline)
        state.update(status="running", steps=steps)
        write_json(root / "run.json", state)
        obs, reset_info = env.reset(seed=(request["seed"] + steps) % 100000)
        physical = PhysicsSummary(env.config.control_hz)
        physical.observe(reset_info.get("physics"))
        pending = {"obs": [obs], "action": [], "reward": [], "terminated": []}
        first = True
        last_save, last_eval, last_progress = steps, steps, steps - 100
        info = {}
        while steps < request["steps"] and not cancelled:
            if steps < request["learning_starts"]:
                normalized_action = rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
            else:
                normalized_action = agent.act(
                    torch.as_tensor(obs, dtype=torch.float32), t0=first, eval_mode=False
                ).numpy()
            low, high = env.action_space.low, env.action_space.high
            action = np.clip(low + (normalized_action + 1) * 0.5 * (high - low), low, high)
            next_obs, reward, terminated, truncated, native_info = env.step(action)
            first = False
            physical.observe(native_info.get("diagnostics", {}).get("physics"))
            pending["obs"].append(next_obs)
            pending["action"].append(normalized_action)
            pending["reward"].append(reward)
            pending["terminated"].append(terminated)
            steps += 1
            obs = next_obs
            if terminated or truncated:
                replay.add(pending)
                with (root / "episodes.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "steps": steps,
                                "return": float(sum(pending["reward"])),
                                "native_success": native_info["native_success"],
                                "physics": physical.to_dict(),
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                obs, reset_info = env.reset()
                physical = PhysicsSummary(env.config.control_hz)
                physical.observe(reset_info.get("physics"))
                pending = {"obs": [obs], "action": [], "reward": [], "terminated": []}
                first = True
            if steps >= request["learning_starts"] and replay.can_sample and not cancelled:

                class Batch:
                    def sample(self):
                        return replay.sample(request["batch_size"])

                losses = agent.update(Batch())
                info = {f"train/{key}": float(value) for key, value in losses.items()}
                if not all(np.isfinite(value) for value in info.values()):
                    raise ValueError("TD-MPC2 produced nonfinite learning statistics")
                updates += 1
            if steps - last_progress >= 100 or cancelled:
                state.update(steps=steps, updates=updates, elapsed_seconds=time.time() - started)
                write_json(root / "run.json", state)
                packet = native_info.get("diagnostics", {}).get("physics", {})
                metrics = {
                    "steps": steps,
                    "updates": updates,
                    "elapsed_seconds": state["elapsed_seconds"],
                    **info,
                    "physics/active_grasps": packet.get("active_grasps", 0),
                    "physics/objects_placed": packet.get("objects_placed", 0),
                }
                with (root / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                last_progress = steps
            if steps - last_save >= request["checkpoint_every"]:
                save_checkpoint(
                    root, agent, replay, pending, request, definition, rng, steps, updates
                )
                last_save = steps
            if steps - last_eval >= request["eval_every"] and not cancelled:
                report = _evaluate(agent, request, definition)
                write_json(root / f"evaluation-{steps:09d}.json", report)
                state["evaluation"] = {
                    "successes": report["successes"],
                    "trials": len(report["trials"]),
                    "mean_return": report["mean_return"],
                }
                last_eval = steps
        if code_identity() != source:
            raise ValueError("Model-based learning source changed while running")
        checkpoint = save_checkpoint(
            root, agent, replay, pending, request, definition, rng, steps, updates
        )
        if cancelled:
            state.update(status="cancelled", steps=steps, updates=updates)
            write_json(root / "run.json", state)
            return state
        report = _evaluate(agent, request, definition)
        report.update(
            checkpoint_sha256=sha256(checkpoint / "model.safetensors"),
            environment_sha256=sha256(checkpoint / "environment.json"),
        )
        write_json(root / "evaluation.json", report)
        write_json(
            root / "external-checkpoint.json",
            {
                "format": "tdmpc2-training",
                "backend": "tdmpc2",
                "checkpoint": checkpoint.relative_to(root).as_posix(),
                "checkpoint_sha256": report["checkpoint_sha256"],
                "environment_sha256": report["environment_sha256"],
                "training_steps": steps,
                "training_seed": request["seed"],
                "request_sha256": sha256(root / "request.json"),
            },
        )
        state.update(
            status="completed",
            steps=steps,
            updates=updates,
            finished_at=time.time(),
            evaluation={
                "successes": report["successes"],
                "trials": len(report["trials"]),
                "mean_return": report["mean_return"],
            },
        )
        write_json(root / "run.json", state)
        write_json(root / "result.json", state)
        return state
    except BaseException as error:
        state.update(
            status="failed", error=f"{type(error).__name__}: {error}", finished_at=time.time()
        )
        write_json(root / "run.json", state)
        raise
    finally:
        if env:
            env.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def evaluate(artifact, output, *, seeds=None):
    from robogogogo.workbench.model_based_policy import ModelBasedActor

    folder, _ = verify_checkpoint(artifact)
    actor = ModelBasedActor(folder)
    request = read_json(folder / "request.json")
    if seeds is not None:
        request["eval_seeds"] = seeds
    validate_request(request)
    report = evaluate_model(actor.controller, request, actor.definition)
    report.update(
        runtime_versions=RUNTIME,
        checkpoint_sha256=sha256(folder / "model.safetensors"),
        environment_sha256=sha256(folder / "environment.json"),
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "evaluation.json", report)
    return report


def prepare(artifact, output):
    from robogogogo_sdk.online import fingerprint

    root = Path(artifact)
    source = read_json(root / "external-checkpoint.json")
    folder, _ = verify_checkpoint(relative_file(root, source["checkpoint"]))
    run = read_json(root / "run.json")
    if run["status"] != "completed":
        raise ValueError("Export requires completed native model-based training")
    for name in ("model.safetensors", "environment.json", "actor.json", "normalization.json"):
        shutil.copy2(folder / name, output / name)
    identity, environment_sha = (
        sha256(output / "model.safetensors"),
        sha256(output / "environment.json"),
    )
    if identity != source["checkpoint_sha256"] or environment_sha != source["environment_sha256"]:
        raise ValueError("Native model source identity changed")
    request = read_json(folder / "request.json")
    definition = read_json(folder / "environment.json")
    write_json(output / "training-recipe.json", request)
    write_json(
        output / "external-checkpoint.json",
        {
            "format": "tdmpc2-safetensors",
            "backend": "tdmpc2",
            "policy_type": "tdmpc2",
            "checkpoint": "model.safetensors",
            "checkpoint_sha256": identity,
            "environment": "environment.json",
            "environment_sha256": environment_sha,
            "profile": PROFILE,
        },
    )
    code = read_json(root / "training-source.json")
    provenance = {
        "backend": "tdmpc2",
        "backend_version": "332f19e CPU port",
        "policy_type": "tdmpc2",
        "learning_method": "online-rl",
        "source": {"kind": "native simulator interaction", "reward": definition["reward"]},
        "training_seed": request["seed"],
        "training_steps": source["training_steps"],
        "optimizer_updates": run["updates"],
        "language_conditioned": False,
        "privileged_state": True,
        "request_sha256": source["request_sha256"],
        "checkpoint_receipt_sha256": sha256(folder / "checkpoint.json"),
        "training_code": {"source_sha256": fingerprint(code), "files": code},
        "scope": "Native TD-MPC2 CPU port with latent model learning/planning and privileged simulator observations; not a reproduction of published benchmark results.",
    }
    if run.get("resumed_from_sha256"):
        provenance.update(
            resumed_from_checkpoint_sha256=run["resumed_from_sha256"],
            resumed_steps=run["resumed_steps"],
        )
    binding = {
        "status": "supported",
        "adapter": "tdmpc2-native",
        "profile": PROFILE,
        "minimum_robogogogo": "0.23.0",
        "environment": "environment.json",
        "environment_sha256": environment_sha,
        "runtime_versions": RUNTIME,
        "task": request["environment"]["task"],
        "robots": request["environment"]["robots"],
    }
    return identity, provenance, binding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    print(
        json.dumps(train(read_json(args.request), args.output, resume=args.resume), allow_nan=False)
    )


if __name__ == "__main__":
    main()
