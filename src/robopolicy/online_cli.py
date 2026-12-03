"""CLI request preparation stays separate from native simulator/model imports."""

from pathlib import Path

from robogogogo_sdk.online import training_request, validate_request

from .artifacts import read_json


def request(config=None, preset=None, resume=None, algorithm=None, **overrides):
    from robogogogo_sdk.model_based import training_request as model_request
    from robogogogo_sdk.model_based import validate_request as model_validate

    constructor = model_request if algorithm == "tdmpc2" else training_request
    if resume:
        from .online import checkpoint_folder

        value = read_json(checkpoint_folder(resume) / "request.json")
    elif config:
        source = read_json(config)
        value = (
            source
            if source.get("schema")
            in {"robopolicy-online-request-v1", "robopolicy-model-based-request-v1"}
            else constructor(source)
        )
    elif preset:
        from robogogogo.workbench.workflows.graph import presets

        rows = [p for p in presets() if p["id"] == preset]
        if len(rows) != 1:
            raise ValueError("Choose an existing RoboGoGoGo manipulation preset")
        value = constructor(rows[0]["config"])
    else:
        raise ValueError("Supply --config, --preset or --resume for online training")
    value.update({k: v for k, v in overrides.items() if v is not None})
    if algorithm is not None and value["algorithm"] != algorithm:
        raise ValueError("Algorithm override differs from the saved request")
    return model_validate(value) if value["algorithm"] == "tdmpc2" else validate_request(value)


def run(operation, **args):
    from .online import evaluate, train

    if operation == "evaluate":
        from .online import checkpoint_folder

        metadata = read_json(checkpoint_folder(args["artifact"]) / "request.json")
        if metadata["algorithm"] == "tdmpc2":
            from .model_based import evaluate
        return evaluate(**args)
    output, resume, dry_run = args.pop("output"), args.get("resume"), args.pop("dry_run")
    value = request(**args)
    if dry_run:
        return {
            "request": value,
            "output": str(Path(output).expanduser().resolve()),
            "scope": "Configuration validation only; native runtime readiness is checked by the training worker.",
        }
    if value["algorithm"] == "tdmpc2":
        from .model_based import train
    return train(value, output, resume=resume)
