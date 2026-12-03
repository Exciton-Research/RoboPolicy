"""Portable model releases for local use and Hugging Face publication."""

import json
import re
import shutil
import tempfile
from pathlib import Path

from . import __version__
from .artifacts import read_json, relative_file, sha256, write_json
from .results import normalize_evidence

SCHEMA = "robopolicy-model-release-v1"
PRIVATE_PATH = re.compile(r"/(?:home|Users)/[^/\s]+/|[A-Za-z]:\\Users\\")
ALLOWED_SUFFIXES = {".json", ".safetensors", ".md", ".txt", ".mp4"}


def _portable_training_config(config):
    """Preserve native model semantics while replacing training-host locations."""
    config = json.loads(json.dumps(config))
    config.pop("pretrained_path", None)
    if "policy" in config:
        config["policy"].pop("pretrained_path", None)
    if "train" in config:  # robomimic
        config["train"]["data"] = [{"path": "datasets/source.hdf5"}]
        config["train"]["output_dir"] = "outputs/training"
        config.get("experiment", {}).pop("ckpt_path", None)
    if "dataset" in config:  # LeRobot
        config["dataset"]["root"] = None
    if "output_dir" in config:
        config["output_dir"] = "outputs/training"
    config.pop("checkpoint_path", None)
    return config


def _check_text_files(folder):
    for file in Path(folder).rglob("*"):
        if ".cache" in file.relative_to(folder).parts:
            continue
        if file.is_file() and file.suffix in {".json", ".md", ".txt"}:
            if PRIVATE_PATH.search(file.read_text()):
                raise ValueError(f"Release contains a training-host path: {file.name}")


def verify_release(folder):
    folder = Path(folder)
    release = read_json(folder / "release.json")
    if release.get("schema") != SCHEMA or not isinstance(release.get("files"), dict):
        raise ValueError("Unsupported model release")
    if not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", release.get("model_id", "")
    ) or not re.fullmatch(r"\d+\.\d+\.\d+", release.get("version", "")):
        raise ValueError("Invalid model release identity")
    required = {
        "README.md",
        "LICENSE",
        "external-checkpoint.json",
        "provenance.json",
        "results/evaluation.json",
        "workbench.json",
    }
    if not required <= set(release["files"]) or len(release["files"]) > 256:
        raise ValueError("Release has missing required files or an excessive inventory")
    for name, identity in release["files"].items():
        file = relative_file(folder, name)
        if any(part.startswith(".") for part in Path(name).parts):
            raise ValueError("Model releases must not list hidden cache or credential files")
        if name != "LICENSE" and file.suffix not in ALLOWED_SUFFIXES:
            raise ValueError("Release files must be data, weights or documentation")
        if file.stat().st_size != identity["bytes"] or sha256(file) != identity["sha256"]:
            raise ValueError(f"Release file changed: {name}")
    unexpected = [
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file()
        and ".cache" not in p.relative_to(folder).parts
        and p.relative_to(folder).as_posix() not in {*release["files"], "release.json"}
    ]
    if unexpected:
        raise ValueError(f"Unlisted files in immutable release: {unexpected[0]}")
    _check_text_files(folder)
    return release


def _prepare_robomimic(artifact, output):
    from safetensors.torch import save_file

    from .robomimic_backend import load_native_checkpoint, verified_checkpoint

    root, metadata, checkpoint, definition = verified_checkpoint(artifact)
    native = load_native_checkpoint(checkpoint)
    if native.get("algo_name") not in {"bc", "iql"} or "nets" not in native.get("model", {}):
        raise ValueError("The inference exporter supports robomimic BC variants and IQL")
    config = _portable_training_config(json.loads(native["config"]))
    allowed = (
        "algo_name",
        "env_metadata",
        "shape_metadata",
        "action_normalization_stats",
        "obs_normalization_stats",
    )
    native_metadata = {key: native[key] for key in allowed if key in native}
    native_metadata["config"] = config
    if native["env_metadata"] != definition["env_metadata"]:
        raise ValueError("Checkpoint and environment metadata differ")
    save_file(
        {
            key: value.detach().cpu().contiguous().clone()
            for key, value in native["model"]["nets"].items()
        },
        str(output / "model.safetensors"),
    )
    write_json(
        output / "native-metadata.json",
        {"schema": "robopolicy-robomimic-inference-v1", "native": native_metadata},
    )
    shutil.copy2(root / metadata["environment"], output / "environment.json")
    identity = metadata["checkpoint_sha256"]
    descriptor = {
        **metadata,
        "format": "robomimic-safetensors",
        "checkpoint": "model.safetensors",
        "checkpoint_sha256": sha256(output / "model.safetensors"),
        "native_metadata_sha256": sha256(output / "native-metadata.json"),
        "source_checkpoint_sha256": identity,
        "environment": "environment.json",
    }
    write_json(output / "external-checkpoint.json", descriptor)
    write_json(output / "training-recipe.json", config)
    return (
        identity,
        {
            "backend": "robomimic",
            "learning_method": "offline-rl" if native["algo_name"] == "iql" else "imitation",
            "backend_version": metadata["backend_version"],
            "source": metadata["source"],
            "source_checkpoint_sha256": identity,
            "language_conditioned": False,
            "privileged_state": any(
                not key.startswith("robot")
                for key in definition["shape_metadata"]["all_shapes"]
                if key not in definition["observation_modalities"].get("rgb", [])
            ),
            "scope": metadata["scope"],
            "training_code_revision": (metadata.get("training_code") or {}).get("git_revision"),
            "training_code": metadata.get("training_code"),
            "training_verification": metadata.get("training_verification"),
            "training_seed": metadata.get("training_seed"),
            "training_device": metadata.get("training_device"),
            "recipe_sha256": metadata.get("recipe_sha256"),
            "weights_only_export": "Optimizer/scheduler/RNG state omitted; native inference tensors preserved",
        },
        {
            "schema": "robopolicy-workbench-link-v1",
            "status": "supported",
            "adapter": "robomimic",
            "environment": "environment.json",
            "environment_sha256": metadata["environment_sha256"],
            "minimum_robogogogo": "0.18.0",
            "minimum_robopolicy": "0.3.0",
            "task": definition["env_metadata"]["env_name"],
            "robots": definition["env_metadata"]["env_kwargs"]["robots"],
            "runtime_versions": definition["runtime_versions"],
        },
    )


def _prepare_lerobot(artifact, output):
    root = Path(artifact).resolve()
    metadata = read_json(root / "external-checkpoint.json")
    if metadata.get("policy_type") not in {"act", "diffusion", "smolvla"}:
        raise ValueError(
            "The LeRobot release exporter supports ACT, Diffusion and SmolVLA; other policy families need an explicit export adapter"
        )
    checkpoint = relative_file(root, metadata["checkpoint"])
    for name, expected in metadata["files"].items():
        if sha256(relative_file(checkpoint, name)) != expected:
            raise ValueError(f"Native LeRobot checkpoint changed: {name}")
    for name in metadata["files"]:
        file = relative_file(checkpoint, name)
        if (
            file.is_file()
            and file.suffix in {".json", ".safetensors", ".txt", ".model"}
            and file.name != "train_config.json"
        ):
            target = relative_file(output, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
    write_json(output / "config.json", _portable_training_config(read_json(output / "config.json")))
    assets = None
    if metadata.get("model_assets"):
        from .lerobot_backend import copy_inventory, verified_model_assets

        asset_root = verified_model_assets(root, metadata)
        assets = {**metadata["model_assets"], "path": "assets/vlm"}
        copy_inventory(asset_root, output / "assets/vlm", assets["source"]["downloaded_files"])
        config = read_json(output / "config.json")
        config.update(vlm_model_name="assets/vlm", load_vlm_weights=False)
        write_json(output / "config.json", config)
    elif metadata["policy_type"] == "smolvla":
        raise ValueError("SmolVLA release needs pinned tokenizer/VLM configuration assets")
    write_json(
        output / "training-recipe.json",
        _portable_training_config(read_json(checkpoint / "train_config.json")),
    )
    if assets:
        training = read_json(output / "training-recipe.json")
        training["policy"]["vlm_model_name"] = "assets/vlm"
        write_json(output / "training-recipe.json", training)
    identity = metadata["files"]["model.safetensors"]
    write_json(
        output / "external-checkpoint.json",
        {
            **metadata,
            "model_assets": assets,
            "checkpoint": ".",
            "source_checkpoint_sha256": identity,
            "files": {
                p.relative_to(output).as_posix(): sha256(p)
                for p in output.rglob("*")
                if p.is_file()
                and p.name not in {"external-checkpoint.json", "training-recipe.json"}
            },
        },
    )
    return (
        identity,
        {
            "backend": "lerobot",
            "learning_method": "imitation",
            "policy_type": metadata["policy_type"],
            "pretrained_source": metadata.get("pretrained_source"),
            "backend_version": metadata["backend_version"],
            "source": metadata["dataset"],
            "source_checkpoint_sha256": identity,
            "language_conditioned": metadata["language_conditioned"],
            "privileged_state": False,
            "scope": f"Public-data {metadata['policy_type']} training run. Offline prediction evidence only; no task success established.",
            "training_code_revision": (metadata.get("training_code") or {}).get("git_revision"),
            "training_code": metadata.get("training_code"),
            "training_verification": metadata.get("training_verification"),
            "training_seed": metadata.get("training_seed"),
            "training_device": metadata.get("training_device"),
            "recipe_sha256": metadata.get("recipe_sha256"),
        },
        {
            "schema": "robopolicy-workbench-link-v1",
            "status": "unpaired",
            "reason": "No verified robogogogo runtime adapter for this checkpoint. Use native LeRobot tools.",
        },
    )


def _model_card(release, provenance, evidence, workbench):
    data = provenance["source"]
    dataset = data.get("repo_id") or data.get("dataset")
    header = [
        "---",
        "license: " + json.dumps(release["license"]),
        "library_name: " + provenance["backend"],
        "pipeline_tag: robotics",
        "tags: [robotics, "
        + (
            "offline-rl"
            if provenance.get("learning_method") == "offline-rl"
            else "imitation-learning"
        )
        + ", robopolicy]",
    ]
    if dataset:
        header += ["datasets:", "- " + str(dataset)]
    if provenance.get("pretrained_source"):
        header += ["base_model: " + provenance["pretrained_source"]["repo_id"]]
    summary = "Offline prediction objective only. Physical success is unknown."
    if evidence["evidence_kind"] == "simulation":
        metrics = evidence["metrics"]
        summary = f"{metrics['successes']}/{metrics['trials']} successful simulated native-task trials; {evidence['protocol']['step_cap']}-step cap."
        if metrics["unknown_outcomes"]:
            summary += f" {metrics['unknown_outcomes']} outcomes are unknown; no Hub success-rate widget is emitted."
        elif dataset:
            header += [
                "model-index:",
                "- name: " + json.dumps(release["model_id"]),
                "  results:",
                "  - task:",
                "      type: robotics",
                "      name: Native simulated manipulation",
                "    dataset:",
                "      type: " + str(dataset),
                "      name: " + json.dumps(workbench["task"] + " fresh reset seeds"),
                "    metrics:",
                "    - type: success_rate",
                "      name: Simulated native task success (%)",
                "      value: " + str(100 * metrics["known_outcome_success_rate"]),
            ]
    header += ["---", ""]
    connect = "robopolicy release workflow --release . --output ../workflow.json"
    native_usage = ""
    if workbench["status"] != "supported":
        connect = "# No verified simulator binding; use native LeRobot inference below."
        native_usage = """```python
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

config = PreTrainedConfig.from_pretrained(".")
config.device = "cpu"
policy = get_policy_class(config.type).from_pretrained(".", config=config).eval()
preprocess, postprocess = make_pre_post_processors(
    config, pretrained_path=".",
    preprocessor_overrides={"device_processor": {"device": "cpu"}},
)
```
"""
        if provenance.get("policy_type") == "smolvla":
            native_usage = """```python
from robopolicy.lerobot_backend import load_lerobot_policy

# Resolves the bundled VLM/tokenizer assets against this release's location.
policy, preprocess, postprocess = load_lerobot_policy(".", device="cpu")
```
The helper requires robopolicy's optional `vla` extra. Task strings are consumed
by the tokenizer; a single-task fine-tune does not establish general instruction following.
"""
    code = provenance.get("training_code")
    code_note = (
        f"Training source SHA256: `{code['source_sha256']}`; Git revision: `{code.get('git_revision')}`; working tree dirty: `{code.get('git_dirty')}`."
        if code
        else "The original training-code Git revision was not captured."
    )
    return (
        "\n".join(header)
        + f"""# {release["model_id"]} — {release["version"]}

{provenance["scope"]}

## Model and data

Backend: {provenance["backend"]} {provenance["backend_version"]}. Language conditioning: {provenance["language_conditioned"]}. Privileged simulator state: {provenance["privileged_state"]}.

Dataset: `{dataset}` at revision `{data.get("revision")}`. Dataset license: `{data.get("license")}`. Weights license: `{release["license"]}`; see LICENSE. Training data is not redistributed. See provenance.json and training-recipe.json for the source and parameters. {code_note}

## Evaluation

{summary}

See [results/evaluation.json](results/evaluation.json) for the checkpoint-bound evidence, exact protocol and limitations. This is a small engineering validation for one trained checkpoint, not evidence of general VLA capability, arbitrary instruction following or transfer to another robot. A selected demonstration is not an aggregate score.

## Use

Install robopolicy with this model's backend profile, then verify and connect:

```sh
robopolicy release verify --release .
{connect}
```

Workbench status: **{workbench["status"]}**. {workbench.get("reason", "The workflow is generated locally so paths remain valid after download. Use --evaluation to reproduce all recorded seeds.")}

{native_usage}

Native LeRobot weights/processors remain directly loadable by LeRobot. The robomimic inference export uses safetensors plus JSON; optimizer state is omitted. No repository-supplied Python code is executed. Runtime versions and controller/observation semantics must match.

Source: [robopolicy](https://github.com/RoboGoGoGo/RoboPolicy), [robogogogo](https://github.com/RoboGoGoGo/RoboGoGoGo).
"""
    )


def prepare_release(artifact, output, *, evidence, model_id, version, license):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", model_id) or not re.fullmatch(
        r"\d+\.\d+\.\d+", version
    ):
        raise ValueError("Use a model slug and a semantic release version")
    if license != "apache-2.0":
        raise ValueError(
            "This first packager supports the project's Apache-2.0 weights license only"
        )
    output = Path(output).expanduser().absolute()
    if output.exists():
        raise ValueError("Model releases are immutable; choose a fresh output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    source = read_json(Path(artifact) / "external-checkpoint.json")
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=output.parent) as pending:
        pending = Path(pending)
        if source["format"] == "robomimic-native":
            identity, provenance, workbench = _prepare_robomimic(artifact, pending)
        elif source["format"] == "lerobot-pretrained":
            identity, provenance, workbench = _prepare_lerobot(artifact, pending)
        else:
            raise ValueError("Prepare from an original robomimic or LeRobot training artifact")
        report = normalize_evidence(
            evidence,
            source_checkpoint_sha256=identity,
            environment_sha256=workbench.get("environment_sha256"),
        )
        if (
            report["evidence_kind"] == "simulation"
            and report["protocol"]["runtime_versions"] != workbench["runtime_versions"]
        ):
            raise ValueError("Evaluation and release simulator versions differ")
        release = {
            "schema": SCHEMA,
            "model_id": model_id,
            "version": version,
            "license": license,
            "backend": provenance["backend"],
            "packager_version": __version__,
            "source_checkpoint_sha256": identity,
            "workbench_status": workbench["status"],
        }
        (pending / "results").mkdir()
        write_json(pending / "results/evaluation.json", report)
        parent = source.get("initialization")
        if parent:
            provenance["initialization"] = parent
        write_json(pending / "provenance.json", provenance)
        write_json(pending / "workbench.json", workbench)
        (pending / "README.md").write_text(_model_card(release, provenance, report, workbench))
        from importlib.metadata import distribution

        legal = distribution("robopolicy")
        candidates = [
            legal.locate_file(p) for p in (legal.files or []) if str(p).endswith("/LICENSE")
        ]
        local = Path(__file__).resolve().parents[2] / "LICENSE"
        license_file = (
            local if local.is_file() else next((p for p in candidates if p.is_file()), None)
        )
        if license_file is None:
            raise ValueError("Installed project license is missing")
        shutil.copy2(license_file, pending / "LICENSE")
        release["files"] = {
            p.relative_to(pending).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(pending.rglob("*"))
            if p.is_file()
        }
        write_json(pending / "release.json", release)
        verify_release(pending)
        pending.rename(output)
    return release


def release_workflow(release, output, *, python=None, evaluation=False):
    from .interop import export_native_workflow

    folder = Path(release).resolve()
    verify_release(folder)
    binding = read_json(folder / "workbench.json")
    if binding["status"] != "supported":
        raise ValueError(binding["reason"])
    if Path(output).absolute().is_relative_to(folder):
        raise ValueError("Write the generated workflow outside the immutable release directory")
    evidence = read_json(folder / "results/evaluation.json")
    seeds = evidence["protocol"]["seeds"]
    return export_native_workflow(
        folder,
        output,
        python=python,
        seeds=seeds if evaluation else seeds[:1],
        steps=evidence["protocol"]["step_cap"],
    )
