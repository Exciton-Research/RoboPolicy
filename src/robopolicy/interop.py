"""Export native framework artifacts to the workbench without importing a simulator."""

import sys
from pathlib import Path

from .artifacts import write_json
from .robomimic_backend import verified_checkpoint

TASK = "robogogogo.environments.robomimic:RoboGoGoGoRobomimic-v0"


def export_native_workflow(
    artifact, output, *, python=None, seeds=None, steps=None, evaluation=None
):
    root, metadata, _, definition = verified_checkpoint(artifact)
    if evaluation is not None:
        from .results import normalize_evidence

        evidence = normalize_evidence(
            evaluation,
            source_checkpoint_sha256=metadata["checkpoint_sha256"],
            environment_sha256=metadata["environment_sha256"],
        )
        if evidence["evidence_kind"] != "simulation":
            raise ValueError("Workflow evaluation requires native simulation evidence")
        protocol = evidence["protocol"]
        if protocol["runtime_versions"] != definition.get("runtime_versions", {}):
            raise ValueError("Evaluation and workflow simulator versions differ")
        if seeds is not None and list(seeds) != protocol["seeds"]:
            raise ValueError("Requested seeds differ from the evaluated protocol")
        if steps is not None and steps != protocol["step_cap"]:
            raise ValueError("Requested steps differ from the evaluated protocol")
        seeds, steps = protocol["seeds"], protocol["step_cap"]
    seeds = [200000] if seeds is None else list(seeds)
    steps = 400 if steps is None else steps
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or type(steps) is not int
        or steps < 1
    ):
        raise ValueError("Choose distinct nonnegative seeds and a positive integer step cap")
    kwargs = definition["env_metadata"]["env_kwargs"]
    cameras = {
        "scene": "rgb",
        **{key: key for key in definition["observation_modalities"].get("rgb", [])},
    }
    task = {
        "backend": "gymnasium",
        "task": TASK,
        "instruction": definition["instruction"],
        "robots": kwargs["robots"],
        "control_hz": kwargs["control_freq"],
        "max_steps": steps,
        "cameras": [],
        "camera_size": [256, 256],
        "kwargs": {
            "definition": str(root / metadata["environment"]),
            "definition_sha256": metadata["environment_sha256"],
            "state_keys": ["state"],
            "image_keys": cameras,
            "success_key": "success",
            "max_steps": steps,
        },
    }
    nodes = [
        {
            "id": "task",
            "type": "task",
            "position": {"x": 20, "y": 20},
            "parameters": {"config": task},
        },
        {
            "id": "goal",
            "type": "goal",
            "position": {"x": 20, "y": 280},
            "parameters": {"text": task["instruction"]},
        },
        {
            "id": "policy",
            "type": "policy",
            "position": {"x": 350, "y": 250},
            "parameters": {
                "kind": "process",
                "command": [
                    str(Path(python or sys.executable).expanduser().absolute()),
                    "-m",
                    "robopolicy.native_policy",
                    "--artifact",
                    str(root),
                ],
                "timeout": 60,
            },
        },
        {
            "id": "simulate",
            "type": "rollout",
            "position": {"x": 680, "y": 100},
            "parameters": {"steps": steps, "seeds": seeds},
        },
        {"id": "inspect", "type": "report", "position": {"x": 1000, "y": 100}, "parameters": {}},
    ]
    edges = [
        {
            "id": f"{a}-{port}-{b}",
            "source": a,
            "target": b,
            "source_port": port,
            "target_port": port,
        }
        for a, port, b in [
            ("task", "task", "simulate"),
            ("goal", "goal", "policy"),
            ("policy", "policy", "simulate"),
            ("simulate", "run", "inspect"),
        ]
    ]
    graph = {
        "schema": "robogogogo-workflow-v1",
        "name": metadata["policy_type"][:120],
        "nodes": nodes,
        "edges": edges,
    }
    write_json(output, graph)
    return graph
