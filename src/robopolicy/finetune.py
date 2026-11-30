"""Verify parent releases and native training contracts before fine-tuning."""

from pathlib import Path

from .artifacts import read_json, sha256
from .releases import verify_release


def parent_release(request):
    initialization = request.get("initialization")
    if not initialization:
        return None
    root = Path(initialization["path"])
    verify_release(root)
    if sha256(root / "release.json") != initialization["release_sha256"]:
        raise ValueError("Initialization release changed after training was requested")
    return root


def lineage(request):
    """Portable provenance: never copy a training host's local release path."""
    return {k: v for k, v in (request.get("initialization") or {}).items() if k != "path"}


def check_lerobot_contract(root, source, policy):
    metadata = read_json(root / "external-checkpoint.json")
    if metadata.get("policy_type") != policy["type"]:
        raise ValueError("Fine-tuning policy architecture differs from the parent")
    saved_config = read_json(root / "config.json")
    for key, value in policy.items():
        if key not in {"device", "push_to_hub"} and saved_config.get(key) != value:
            raise ValueError(f"Fine-tuning policy setting {key} differs from the parent")
    previous = metadata["dataset"]
    for key in ("robot_type", "fps"):
        if previous.get(key) is None or previous[key] != source.get(key):
            raise ValueError(f"Fine-tuning requires the same native {key}")

    def features(data):
        return {
            name: {key: value.get(key) for key in ("dtype", "shape", "names")}
            for name, value in data["features"].items()
            if name == "action" or name.startswith("observation.")
        }

    if features(previous) != features(source):
        raise ValueError("Fine-tuning native observation/action features differ from the parent")


def check_robomimic_contract(native, env_metadata, config):
    import json

    previous = json.loads(native["config"])
    if any(
        native["env_metadata"].get(key) != env_metadata.get(key)
        for key in ("env_name", "env_version", "type", "env_kwargs")
    ):
        raise ValueError("Fine-tuning requires the same native robot, controller and environment")
    # Native training writes derived scheduling counters into optim_params.
    # They are deliberately reset for fine-tuning with a fresh optimizer.
    current = json.loads(json.dumps(config))
    for value in (previous, current):
        for optimizer in value["algo"].get("optim_params", {}).values():
            optimizer.pop("num_epochs", None)
            optimizer.pop("num_train_batches", None)
    for key in ("algo_name", "algo", "observation"):
        if previous[key] != current[key]:
            raise ValueError(f"Fine-tuning recipe {key} differs from the parent model")
    for key in ("hdf5_normalize_obs", "hdf5_normalize_actions"):
        if previous["train"].get(key) != config["train"].get(key):
            raise ValueError("Fine-tuning normalization differs from the parent model")
