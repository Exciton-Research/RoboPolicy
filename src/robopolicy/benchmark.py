"""The reference experiment uses robogogogo's physical environment and recorder."""

import hashlib
from pathlib import Path

import numpy as np

from .artifacts import canonical_contract, contract_hash, read_json, sha256, write_json

GOALS = {color: f"Reach above the {color} cube." for color in ("red", "blue")}
TASK = "robogogogo.environments.color_reach:RoboGoGoGoColorReach-v0"


def task_config(color="red", *, size=64, max_steps=400):
    from robogogogo.workbench.contracts import TaskConfig

    if color not in GOALS:
        raise ValueError("Reference task supports red and blue goals")
    return TaskConfig(
        "gymnasium",
        TASK,
        GOALS[color],
        robots=("PlanarArm2",),
        control_hz=20,
        max_steps=max_steps,
        kwargs={
            "target_color": color,
            "width": size,
            "height": size,
            "max_steps": max_steps,
            "state_keys": ["proprio"],
            "image_keys": {"scene": "rgb"},
            "success_key": "success",
        },
    )


def make_environment(color="red", *, size=64, max_steps=400):
    from robogogogo.workbench.backends import make_environment as make

    return make(task_config(color, size=size, max_steps=max_steps))


def observation_hash(observation):
    digest = hashlib.sha256(observation.state.tobytes())
    for name, pixels in sorted(observation.images.items()):
        digest.update(name.encode())
        digest.update(pixels.tobytes())
    return digest.hexdigest()


def teacher_action(observation, info):
    # The teacher explicitly uses simulator poses. The learner never receives info.
    return np.clip(
        (np.asarray(info["target_xy"]) - observation.state[-2:]) * 0.6 / 0.03, -1, 1
    ).astype(np.float32)


def collect(output, *, train_layouts=256, validation_layouts=32, size=64, max_steps=400):
    from robogogogo.workbench.episodes import Episode, EpisodeWriter

    if (
        min(train_layouts, validation_layouts) < 1
        or train_layouts > 100000
        or validation_layouts > 100000
    ):
        raise ValueError("Choose 1–100000 layouts per split")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    episodes = output / "episodes"
    episodes.mkdir()
    environment = make_environment(size=size, max_steps=max_steps)
    rows, contract = [], None
    manifest = {
        "schema": "robopolicy-dataset-v1",
        "complete": False,
        "benchmark": "color-reach-v1",
        "camera": "scene",
        "episodes": rows,
        "split_rule": "Paired goals share a layout seed; train 0+, validation 100000+, evaluation 200000+.",
        "teacher": {
            "type": "scripted geometric expert",
            "uses_privileged_state": True,
            "policy_inputs": "teacher only: native object XY poses; learner: RGB, robot proprioception and instruction",
        },
    }
    write_json(output / "dataset.json", manifest)
    try:
        for split, count, offset in (
            ("train", train_layouts, 0),
            ("validation", validation_layouts, 100000),
        ):
            for layout in range(count):
                seed = offset + layout
                initial = None
                for color, instruction in GOALS.items():
                    observation = environment.reset(seed)
                    environment.configure_episode_goal(instruction)
                    current = canonical_contract(environment.spec.to_dict())
                    if contract is None:
                        contract = current
                    if contract_hash(contract) != contract_hash(current):
                        raise ValueError("Dataset contains incompatible native contracts")
                    start_hash = observation_hash(observation)
                    if initial is not None and initial != start_hash:
                        raise ValueError("Paired goals changed initial observations")
                    initial = start_hash
                    name = f"{split}-{seed:06d}-{color}.zip"
                    writer = EpisodeWriter(
                        episodes,
                        environment.spec,
                        observation,
                        seed=seed,
                        policy={
                            "name": "geometric-expert",
                            "runtime": {
                                "uses_instruction": True,
                                "uses_privileged_state": True,
                                "effective_instruction": instruction,
                            },
                        },
                    )
                    try:
                        for step in range(max_steps):
                            info = environment.env.unwrapped.info()
                            action = teacher_action(observation, info)
                            result = environment.step(action)
                            writer.append(action, result)
                            observation = result.observation
                            if result.terminated or result.truncated:
                                break
                        writer.save(
                            episodes / name,
                            end_reason="terminated" if result.terminated else "truncated",
                        )
                    finally:
                        writer.close()
                    episode = Episode(episodes / name)
                    rows.append(
                        {
                            "path": "episodes/" + name,
                            "sha256": sha256(episodes / name),
                            "split": split,
                            "layout_seed": seed,
                            "instruction": instruction,
                            "steps": episode.steps,
                            "success": episode.summary()["success"],
                            "initial_observation_sha256": start_hash,
                        }
                    )
                if layout % 16 == 0 or layout + 1 == count:
                    manifest["contract"] = contract
                    manifest["contract_sha256"] = contract_hash(contract)
                    write_json(output / "dataset.json", manifest)
                    print(
                        f"[collect] {split} layouts {layout + 1}/{count}; {sum(r['steps'] for r in rows)} recorded transitions",
                        flush=True,
                    )
        manifest["complete"] = True
        manifest["teacher_success_rate"] = sum(r["success"] is True for r in rows) / len(rows)
        manifest["contract"] = contract
        manifest["contract_sha256"] = contract_hash(contract)
        write_json(output / "dataset.json", manifest)
    finally:
        environment.close()
    return manifest


def dataset_manifest(path):
    path = Path(path)
    path = path / "dataset.json" if path.is_dir() else path
    from robogogogo_sdk.datasets import read_dataset_manifest

    manifest = read_dataset_manifest(path)
    if manifest.get("source_provenance_sha256"):
        from robogogogo_sdk.datasets import relative_dataset_file
        from robogogogo_sdk.scenarios import validate_resolution_lock

        source = relative_dataset_file(path.parent, "scenario.json")
        if (
            source.stat().st_size > 8_000_000
            or sha256(source) != manifest["source_provenance_sha256"]
        ):
            raise ValueError("Scenario provenance changed since export")
        provenance = read_json(source)
        if provenance.get("resolution") is not None:
            validate_resolution_lock(provenance["resolution"])
    return path, manifest
