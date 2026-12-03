"""CLI request preparation stays separate from native simulator/model imports."""

from pathlib import Path

from robogogogo_sdk.online import training_request, validate_request

from .artifacts import read_json


def request(config=None, preset=None, resume=None, **overrides):
    if resume:
        from .online import checkpoint_folder

        value = read_json(checkpoint_folder(resume) / "request.json")
    elif config:
        source = read_json(config)
        value = (
            source
            if source.get("schema") == "robopolicy-online-request-v1"
            else training_request(source)
        )
    elif preset:
        from robogogogo.workbench.workflows.graph import presets

        rows = [p for p in presets() if p["id"] == preset]
        if len(rows) != 1:
            raise ValueError("Choose an existing RoboGoGoGo manipulation preset")
        value = training_request(rows[0]["config"])
    else:
        raise ValueError("Supply --config, --preset or --resume for online training")
    value.update({k: v for k, v in overrides.items() if v is not None})
    return validate_request(value)


def run(operation, **args):
    from .online import evaluate, train

    if operation == "evaluate":
        return evaluate(**args)
    output, resume, dry_run = args.pop("output"), args.get("resume"), args.pop("dry_run")
    value = request(**args)
    if dry_run:
        return {
            "request": value,
            "output": str(Path(output).expanduser().resolve()),
            "scope": "Configuration validation only; native runtime readiness is checked by the training worker.",
        }
    return train(value, output, resume=resume)
