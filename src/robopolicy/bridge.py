"""robogogogo's isolated model-process protocol, with explicit artifact provenance."""

import base64
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .policy import Policy


def serve(checkpoint, *, device="cpu"):
    with contextlib.redirect_stdout(sys.stderr):
        policy = Policy(checkpoint, device=device)
    ready = False
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request["type"] == "reset":
                    policy.validate_environment(request["environment"])
                    ready = True
                    response = {"ready": True, "metadata": policy.metadata}
                elif request["type"] == "observation" and ready:
                    camera = request["images"][policy.processor["camera"]]
                    if camera["encoding"] != "png":
                        raise ValueError("Use lossless PNG observations")
                    with Image.open(
                        io.BytesIO(base64.b64decode(camera["data"], validate=True))
                    ) as picture:
                        pixels = np.array(picture.convert("RGB"))
                    action = policy.predict(
                        rgb=pixels, state=request["state"], instruction=request["instruction"]
                    )
                    response = {"action": action.tolist(), "diagnostics": policy.last_diagnostics}
                else:
                    raise ValueError("Reset and validate the environment before inference")
            response["id"] = request["id"]
        except Exception as error:
            response = {
                "id": request.get("id") if isinstance(request, dict) else None,
                "error": f"{type(error).__name__}: {error}",
            }
        print(json.dumps(response, allow_nan=False), flush=True)


def export_workflow(
    checkpoint, output, *, color="red", python=None, dataset=None, instruction=None, max_steps=400
):
    from .benchmark import task_config

    checkpoint = Path(checkpoint).expanduser().resolve()
    policy = Policy(checkpoint)
    if dataset is not None:
        from .native_evaluate import dataset_binding

        config = dataset_binding(dataset, policy, instruction=instruction, max_steps=max_steps)
    else:
        config = task_config(
            color, size=policy.config["model"]["image_shape"][1], max_steps=max_steps
        )

    def node(identity, node_type, x, y, **parameters):
        return {
            "id": identity,
            "type": node_type,
            "position": {"x": x, "y": y},
            "parameters": parameters,
        }

    def edge(source, port, target):
        return {
            "id": f"{source}-{port}-{target}",
            "source": source,
            "target": target,
            "source_port": port,
            "target_port": port,
        }

    graph = {
        "schema": "robogogogo-workflow-v1",
        "name": f"RoboPolicy GoalBC · {config.task}"[:120],
        "nodes": [
            node("task", "task", 20, 20, config=config.to_dict()),
            node("goal", "goal", 20, 280, text=config.instruction),
            node(
                "policy",
                "policy",
                350,
                250,
                kind="process",
                command=[
                    # Resolving a venv interpreter symlink selects the base Python
                    # and silently loses the model's installed dependencies.
                    str(Path(python or sys.executable).expanduser().absolute()),
                    "-m",
                    "robopolicy",
                    "serve",
                    "--checkpoint",
                    str(checkpoint),
                ],
                timeout=60,
            ),
            node("simulate", "rollout", 680, 100, steps=max_steps, seeds=[200000]),
            node("inspect", "report", 1000, 100),
        ],
        "edges": [
            edge("task", "task", "simulate"),
            edge("goal", "goal", "policy"),
            edge("policy", "policy", "simulate"),
            edge("simulate", "run", "inspect"),
        ],
    }
    from robogogogo.workbench.workflows.graph import validate_graph

    graph = json.loads(json.dumps(graph))
    validate_graph(graph)
    with Path(output).open("x") as stream:
        stream.write(json.dumps(graph, indent=2) + "\n")
    return graph
