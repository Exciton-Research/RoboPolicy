"""Export native framework artifacts to the workbench without importing a simulator."""

import sys
from pathlib import Path

from .artifacts import write_json
from .robomimic_backend import verified_checkpoint

TASK = "robogogogo.environments.robomimic:RoboGoGoGoRobomimic-v0"


def export_native_workflow(artifact, output, *, python=None, seeds=None):
    root, metadata, _, definition = verified_checkpoint(artifact)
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
        "max_steps": 400,
        "cameras": [],
        "camera_size": [256, 256],
        "kwargs": {
            "definition": str(root / metadata["environment"]),
            "definition_sha256": metadata["environment_sha256"],
            "state_keys": ["state"],
            "image_keys": cameras,
            "success_key": "success",
            "max_steps": 400,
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
            "parameters": {"steps": 400, "seeds": seeds or [200000]},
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
