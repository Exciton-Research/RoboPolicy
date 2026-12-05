"""Framework-independent policy discovery, training options and code provenance."""

import hashlib
import json
import subprocess
from pathlib import Path

from . import __version__


def train_policy(
    *,
    recipe=None,
    python=None,
    init_release=None,
    dry_run=False,
    pretrained=None,
    model_assets=None,
    **options,
):
    """Keep the reference example compatible while routing native recipe training."""
    if recipe not in {None, "goalbc-color-reach", "goalbc-native"}:
        from .upstream import train_upstream

        for key in ("learning_rate", "checkpoint_every", "resume"):
            if options.pop(key, None) is not None:
                raise ValueError(f"{key} is a GoalBC option; edit the native recipe instead")
        return train_upstream(
            recipe,
            python=python,
            init_release=init_release,
            dry_run=dry_run,
            pretrained=pretrained,
            model_assets=model_assets,
            **options,
        )
    if (
        any(value is not None for value in (python, init_release, pretrained, model_assets))
        or dry_run
    ):
        raise ValueError(
            "Initialization, model assets, --python and --dry-run require a native training recipe"
        )
    from .train import train

    defaults = {
        "steps": 20000,
        "batch_size": 128,
        "learning_rate": 0.0005,
        "seed": 0,
        "device": "auto",
        "checkpoint_every": 500,
    }
    for key, value in defaults.items():
        if options.get(key) is None:
            options[key] = value
    return train(**options)


def recipe_identity(recipe):
    return hashlib.sha256(
        json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def code_identity():
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for file in sorted(package.rglob("*")):
        if file.is_file() and file.suffix in {".py", ".json"}:
            name = file.relative_to(package).as_posix().encode()
            payload = file.read_bytes()
            digest.update(len(name).to_bytes(8, "big") + name)
            digest.update(len(payload).to_bytes(8, "big") + payload)
    result = {
        "package_version": __version__,
        "source_sha256": digest.hexdigest(),
        "git_revision": None,
        "git_dirty": None,
    }
    root = package.parent.parent
    if (root / ".git").exists():
        try:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
            )
            status = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
            result.update(
                git_revision=revision.stdout.strip(), git_dirty=bool(status.stdout.strip())
            )
        except (OSError, subprocess.CalledProcessError):
            pass
    return result


def resolve_device(requested, configured, *, cuda_available):
    selected = (
        requested if requested is not None else ("auto" if configured == "cuda" else configured)
    )
    if selected not in {"auto", "cpu", "cuda"}:
        raise ValueError("Choose auto, cpu or cuda for training")
    if selected == "auto":
        return "cuda" if cuda_available else "cpu"
    if selected == "cuda" and not cuda_available:
        raise ValueError(
            "CUDA training was requested but CUDA is unavailable in the selected backend environment"
        )
    return selected


def describe_recipe(recipe):
    config, backend = recipe["config"], recipe["backend"]
    if backend == "lerobot":
        algorithm = config["policy"]["type"]
        family = {
            "act": "action-chunking",
            "diffusion": "diffusion",
            "smolvla": "vla",
            "pi0": "vla",
            "pi05": "vla",
            "pi0_fast": "vla",
        }.get(algorithm, "custom-native")
        language = family == "vla" if family != "custom-native" else None
        observations = ["state", "rgb"]
        if language:
            observations.append("text")
        method = "imitation"
    else:
        algorithm = config["algo_name"]
        if algorithm == "bc":
            family = (
                "recurrent-bc"
                if config.get("algo", {}).get("rnn", {}).get("enabled")
                else "feed-forward-bc"
            )
        else:
            family = {"iql": "offline-rl", "diffusion_policy": "diffusion"}.get(
                algorithm, "custom-native"
            )
        language = False if family != "custom-native" else None
        modalities = config.get("observation", {}).get("modalities", {}).get("obs", {})
        observations = ["state"] + (["rgb"] if modalities.get("rgb") else [])
        method = (
            "offline-rl" if algorithm in {"iql", "bcq", "cql", "td3_bc", "iris"} else "imitation"
        )
    return {
        "family": family,
        "algorithm": algorithm,
        "learning_method": method,
        "language_conditioned": language,
        "observation_modalities": observations,
        "backend": backend,
        "backend_version": recipe["backend_version"],
        "scope": recipe["scope"],
    }


def policy_catalog():
    from .upstream import recipes

    return {
        "schema": "robopolicy-training-catalog-v1",
        "recipes": [
            {
                "id": name,
                "name": recipe["name"],
                "pretrained": recipe.get("pretrained"),
                **describe_recipe(recipe),
            }
            for name, recipe in sorted(recipes().items())
        ],
        "reference_example": {
            "id": "goalbc-color-reach",
            "generated_dataset_recipe": "goalbc-native",
            "family": "bounded-language-bc",
            "learning_method": "imitation",
            "language_conditioned": True,
            "observation_modalities": ["state", "rgb", "instruction-tokens"],
            "scope": "Closed-instruction RGB/state baseline with native generated-dataset training/evaluation. Useful held-out manipulation performance remains unestablished; not a pretrained general VLA.",
        },
        "future_integrations": [
            {
                "family": "general-vla-evaluation",
                "status": "not-validated",
                "scope": "Physical deployment and controlled multi-instruction evaluation beyond single-task prediction remain unvalidated.",
            },
            {
                "family": "online-rl",
                "status": "not-implemented",
                "scope": "Environment interaction, replay/rollouts and learning evaluation required.",
            },
        ],
    }
