"""Optional LeRobot backend. Uses native configs, trainer, processors and checkpoints."""

import argparse
import copy
import importlib.metadata
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .artifacts import read_json, relative_file, sha256, write_json
from .finetune import check_lerobot_contract, lineage, parent_release
from .pretrained import verified_pretrained
from .training import resolve_device
from .upstream import verify_training_request

SMOLVLA_NORMALIZATION = (
    "Numeric state/action statistics fitted on training episodes only; "
    "RGB normalizer is identity. Native SmolVLA resizing/padding and rescaling to [-1, 1] apply."
)


def episode_split(rows, selected, fraction):
    if not 0 < fraction < 1:
        raise ValueError("Use a held-out episode fraction between zero and one")
    indices = [row["episode_index"] for row in rows]
    if any(type(index) is not int or index < 0 for index in indices) or len(indices) != len(
        set(indices)
    ):
        raise ValueError("Episode metadata requires distinct nonnegative integer indices")
    by_id = {row["episode_index"]: row for row in rows}
    selected = list(sorted(by_id)) if selected is None else selected
    if any(type(index) is not int or index < 0 for index in selected):
        raise ValueError("Choose distinct existing episode indices")
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= set(by_id):
        raise ValueError("Choose distinct existing episode indices")
    groups = {}
    for index in selected:
        tasks = by_id[index]["tasks"]
        groups.setdefault(tasks[0] if tasks else "", []).append(index)
    train, validation = [], []
    for episodes in groups.values():
        count = math.ceil(len(episodes) * fraction)
        train.extend(episodes[:-count])
        validation.extend(episodes[-count:])
    if not train or not validation:
        raise ValueError("Episode split must leave both training and validation data")
    return selected, train, validation


def prepare_dataset(source, output, *, selected=None, fraction=0.2):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    source, output = Path(source), Path(output)
    info = read_json(source / "meta/info.json")
    if info.get("codebase_version") != "v3.0":
        raise ValueError("The training-view adapter currently requires LeRobot v3.0 datasets")
    rows = []
    for file in sorted((source / "meta/episodes").rglob("*.parquet")):
        columns = pq.read_schema(file).names
        rows.extend(
            pq.read_table(
                file, columns=["episode_index"] + (["tasks"] if "tasks" in columns else [])
            ).to_pylist()
        )
    # Some converted v3 datasets omit episode.tasks. Recover exact task groups
    # from native frame task_index values rather than treating all tasks as one.
    recovered_tasks = any("tasks" not in row for row in rows)
    if recovered_tasks:
        task_table = pq.read_table(source / "meta/tasks.parquet").to_pandas()
        task_names = {int(row["task_index"]): name for name, row in task_table.iterrows()}
        if any(not isinstance(name, str) or not name for name in task_names.values()):
            raise ValueError("Native task table must map task indices to instruction strings")
        groups = {}
        for file in sorted((source / "data").rglob("*.parquet")):
            table = pq.read_table(file, columns=["episode_index", "task_index"])
            for row in table.to_pylist():
                groups.setdefault(row["episode_index"], set()).add(row["task_index"])
        for row in rows:
            if "tasks" not in row:
                if not groups.get(row["episode_index"]):
                    raise ValueError("Episode has no native task assignment")
                row["tasks"] = [task_names[i] for i in sorted(groups[row["episode_index"]])]
    selected, train, validation = episode_split(rows, selected, fraction)
    keys = [
        name
        for name, feature in info["features"].items()
        if (name == "action" or name.startswith("observation."))
        and feature["dtype"] not in {"video", "image"}
    ]
    arrays = {key: [] for key in keys}
    for file in sorted((source / "data").rglob("*.parquet")):
        table = pq.read_table(file, columns=["episode_index", *keys])
        table = table.filter(pc.is_in(table["episode_index"], value_set=pa.array(train)))
        for key in keys:
            arrays[key].extend(table[key].to_pylist())
    stats = read_json(source / "meta/stats.json")
    for key, values in arrays.items():
        array = np.asarray(values, dtype=np.float64)
        if not len(array) or not np.isfinite(array).all():
            raise ValueError(f"Missing or nonfinite training feature: {key}")
        stats[key] = {
            "mean": array.mean(0).tolist(),
            "std": np.maximum(array.std(0), 1e-6).tolist(),
            "min": array.min(0).tolist(),
            "max": array.max(0).tolist(),
            "count": [len(array)],
            **{
                f"q{q:02d}": np.quantile(array, q / 100, axis=0).tolist()
                for q in (1, 10, 50, 90, 99)
            },
        }
    output.mkdir(parents=True, exist_ok=False)
    episode_tasks = {row["episode_index"]: row["tasks"] for row in rows}
    derived_metadata = {}
    for file in source.rglob("*"):
        relative = file.relative_to(source)
        if (
            not file.is_file()
            or ".cache" in relative.parts
            or relative.as_posix() == "meta/stats.json"
        ):
            continue
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if (
            recovered_tasks
            and relative.parts[:2] == ("meta", "episodes")
            and file.suffix == ".parquet"
        ):
            table = pq.read_table(file)
            if "tasks" not in table.column_names:
                table = table.append_column(
                    "tasks",
                    pa.array(
                        [episode_tasks[i] for i in table["episode_index"].to_pylist()],
                        type=pa.list_(pa.string()),
                    ),
                )
                pq.write_table(table, target)
                derived_metadata[relative.as_posix()] = sha256(target)
                continue
        try:
            os.link(file, target)
        except OSError:
            shutil.copy2(file, target)
    write_json(output / "meta/stats.json", stats)
    report = {
        "selected_episodes": selected,
        "train_episodes": train,
        "validation_episodes": validation,
        "normalization": "Numeric policy features fitted on training episodes only; RGB uses fixed ImageNet statistics.",
        "numeric_features": keys,
        "training_transitions": len(arrays["action"]),
        "training_stats_sha256": sha256(output / "meta/stats.json"),
        "derived_episode_metadata": derived_metadata,
    }
    write_json(output.parent / "split.json", report)
    return report


def prepare_public_initialization(request, root, config):
    """Make a derived local model view; never modify a verified public download."""
    public = request.get("pretrained")
    assets = request.get("model_assets")
    asset_metadata = None
    asset_path = None
    if assets:
        data, source, digest = verified_pretrained(assets["path"], assets_only=True)
        if digest != assets["source_manifest_sha256"]:
            raise ValueError("Public model assets changed after training was requested")
        asset_path = root / "model-assets"
        copy_inventory(data, asset_path, source["downloaded_files"])
        asset_metadata = {
            "path": "model-assets",
            "source": source,
            "source_manifest_sha256": digest,
        }
    if not public:
        return asset_metadata
    data, source, digest = verified_pretrained(public["path"])
    if digest != public["source_manifest_sha256"]:
        raise ValueError("Public pretrained model changed after training was requested")
    initial = root / "initial-model"
    copy_inventory(data, initial, source["downloaded_files"])
    native = read_json(initial / "config.json")
    if native["type"] != config["policy"]["type"]:
        raise ValueError("Public pretrained policy architecture differs from the recipe")
    native.update(config["policy"])
    native.update(pretrained_path=str(initial), pretrained_revision=None)
    if asset_path is not None:
        if native["type"] == "smolvla":
            native.update(vlm_model_name=str(asset_path), load_vlm_weights=False)
        elif native["type"] == "pi05":
            native["text_tokenizer_name"] = str(asset_path)
        else:
            raise ValueError("Pinned model assets currently support SmolVLA and PI05")
        processor_path = initial / "policy_preprocessor.json"
        processor = read_json(processor_path)
        for step in processor["steps"]:
            if step.get("registry_name") == "tokenizer_processor":
                step["config"]["tokenizer_name"] = str(asset_path)
        write_json(processor_path, processor)
    config["policy"] = native
    write_json(initial / "config.json", native)
    return asset_metadata


def copy_inventory(source, output, inventory):
    output.mkdir(parents=True, exist_ok=False)
    for name in inventory:
        target = relative_file(output, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(relative_file(source, name), target)
        except OSError:
            shutil.copy2(relative_file(source, name), target)


def verified_model_assets(root, metadata):
    assets = metadata.get("model_assets")
    if not assets:
        return None
    path = relative_file(root, assets["path"])
    for name, expected in assets["source"]["downloaded_files"].items():
        if sha256(relative_file(path, name)) != expected:
            raise ValueError(f"Pinned model asset changed: {name}")
    return path


def load_lerobot_policy(artifact, *, device="cpu"):
    """Load a verified native checkpoint or moved inference release with local assets."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    root = Path(artifact).expanduser().resolve()
    metadata = read_json(root / "external-checkpoint.json")
    checkpoint = relative_file(root, metadata["checkpoint"])
    for name, expected in metadata["files"].items():
        if sha256(relative_file(checkpoint, name)) != expected:
            raise ValueError(f"Native LeRobot checkpoint changed: {name}")
    config = PreTrainedConfig.from_pretrained(str(checkpoint))
    config.device = device
    assets = verified_model_assets(root, metadata)
    if assets is not None:
        if config.type == "pi05":
            config.text_tokenizer_name = str(assets)
        else:
            config.vlm_model_name = str(assets)
            config.load_vlm_weights = False
    if config.type == "pi05":
        from .pi05 import load_pi05_checkpoint

        policy = load_pi05_checkpoint(get_policy_class(config.type), config, checkpoint, device)
    else:
        policy = (
            get_policy_class(config.type).from_pretrained(str(checkpoint), config=config).eval()
        )
    preprocess, postprocess = make_pre_post_processors(
        config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={
            "device_processor": {"device": device},
            **({"tokenizer_processor": {"tokenizer_name": str(assets)}} if assets else {}),
        },
    )
    return policy, preprocess, postprocess


def write_offline_evidence(
    root, metadata, *, steps, validation, filename="offline-validation.json"
):
    """Bind logged native objectives only when validation includes the final checkpoint step."""
    if not validation or validation[-1]["step"] != steps:
        return None
    if any(not math.isfinite(row["native_eval_loss"]) for row in validation):
        raise ValueError("Native held-out objective is not finite")
    name = filename
    policy_type = metadata["policy_type"]
    normalization = metadata["split"]["normalization"]
    if policy_type == "smolvla":
        normalization = SMOLVLA_NORMALIZATION
    objective = {
        "act": "ACT VAE",
        "diffusion": "diffusion denoising",
        "smolvla": "SmolVLA flow-matching",
    }.get(policy_type, "policy")
    write_json(
        relative_file(root, name),
        {
            "schema": "robopolicy-public-data-validation-v1",
            "dataset": metadata["dataset"]["repo_id"],
            "revision": metadata["dataset"]["revision"],
            "policy": policy_type,
            "steps": steps,
            "model_sha256": metadata["files"]["model.safetensors"],
            "train_episodes": metadata["split"]["train_episodes"],
            "validation_episodes": metadata["split"]["validation_episodes"],
            "normalization": normalization,
            "validation": validation,
            "evaluation_unit": f"Capped held-out native {objective} objective; logged to four decimal places.",
            "scope": "Offline prediction only. No physical task success or controlled instruction-following result established.",
        },
    )
    return name


def run(request):
    verify_training_request(request)
    import torch

    version = importlib.metadata.version("lerobot")
    recipe = request["recipe"]
    if version != recipe["backend_version"]:
        raise ValueError(f"Recipe requires LeRobot {recipe['backend_version']}, found {version}")
    if recipe["config"]["policy"]["type"] == "pi05":
        from robogogogo_sdk.libero_profiles import MODEL_RUNTIME

        for name, expected in MODEL_RUNTIME.items():
            if importlib.metadata.version(name).split("+")[0] != expected:
                raise ValueError(
                    f"PI05 requires {name}=={expected}; use the separate setup-pi05 profile"
                )
    root = Path(request["output"])
    config = copy.deepcopy(recipe["config"])
    asset_metadata = prepare_public_initialization(request, root, config)
    parent = parent_release(request)
    if parent:
        check_lerobot_contract(parent, request["source"], config["policy"])
        parent_assets = read_json(parent / "external-checkpoint.json")
        source_assets = verified_model_assets(parent, parent_assets)
        if source_assets is not None and asset_metadata is None:
            asset_metadata = copy.deepcopy(parent_assets["model_assets"])
            asset_metadata["path"] = "model-assets"
            copy_inventory(
                source_assets, root / "model-assets", asset_metadata["source"]["downloaded_files"]
            )
    overrides = request["overrides"]
    for key in ("steps", "batch_size"):
        if overrides[key] is not None:
            config[key] = overrides[key]
    if overrides.get("seed") is not None:
        config["seed"] = overrides["seed"]
    config["policy"]["device"] = resolve_device(
        overrides.get("device"),
        config["policy"].get("device", "auto"),
        cuda_available=torch.cuda.is_available(),
    )
    split = prepare_dataset(
        request["dataset"],
        root / "prepared-dataset",
        selected=recipe.get("episodes"),
        fraction=config["dataset"]["eval_split"],
    )
    if config["policy"]["type"] in {"smolvla", "pi05"}:
        split["normalization"] = (
            SMOLVLA_NORMALIZATION
            if config["policy"]["type"] == "smolvla"
            else "Numeric state/action statistics fitted on training episodes only; RGB identity normalization. Native PI05 resizing and state-token prompts apply; published normalization modes are preserved."
        )
        write_json(root / "split.json", split)
    config["dataset"].update(
        repo_id=request["source"]["repo_id"],
        revision=request["source"]["revision"],
        root=str(root / "prepared-dataset"),
        episodes=split["selected_episodes"],
        use_imagenet_stats=True,
    )
    # Uploads, remote jobs and telemetry stay off for these local recipes.
    config["output_dir"] = str(root / "native-output")
    config["policy"]["push_to_hub"] = False
    config["trackio"] = {"enable": False}
    config["job"] = {"target": "local"}
    config["save_checkpoint_to_hub"] = False
    config["env_eval_freq"] = 0
    write_json(root / "upstream-config.json", config)
    scratch = root / "tmp"
    scratch.mkdir()
    env = {
        **os.environ,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4"),
        "TMPDIR": str(scratch),
    }
    validation = []
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "robopolicy.pi05"
            if config["policy"]["type"] == "pi05"
            else "lerobot.scripts.lerobot_train",
            "--config_path",
            str(root / "upstream-config.json"),
            *(
                [
                    f"--policy.path={parent}",
                    f"--policy.device={config['policy']['device']}",
                    "--policy.push_to_hub=false",
                    *(
                        [
                            f"--policy.vlm_model_name={root / 'model-assets'}",
                            "--policy.load_vlm_weights=false",
                        ]
                        if asset_metadata
                        else []
                    ),
                ]
                if parent
                else []
            ),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in process.stdout:
        print(line, end="", flush=True)
        match = re.search(r"step (\d+): eval_loss=([-+\d.eE]+)", line)
        if match:
            validation.append({"step": int(match[1]), "native_eval_loss": float(match[2])})
    if process.wait():
        raise RuntimeError(f"Native LeRobot trainer exited {process.returncode}")
    checkpoint = root / "native-output/checkpoints/last/pretrained_model"
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError("Trainer returned without a complete native checkpoint")
    verification = verify_training_request(request)
    metadata = {
        "schema": "robopolicy-external-checkpoint-v1",
        "format": "lerobot-pretrained",
        "backend": "lerobot",
        "backend_version": version,
        "checkpoint": str(checkpoint.relative_to(root)),
        "policy_type": config["policy"]["type"],
        "language_conditioned": {
            "act": False,
            "diffusion": False,
            "smolvla": True,
            "pi0": True,
            "pi05": True,
            "pi0_fast": True,
        }.get(config["policy"]["type"]),
        "dataset": {
            key: request["source"][key]
            for key in ("repo_id", "revision", "license", "robot_type", "fps", "features")
        },
        "source_manifest_sha256": request["source_manifest_sha256"],
        "initialization": lineage(request),
        "pretrained_source": (request.get("pretrained") or {}).get("source"),
        "model_assets": asset_metadata,
        "recipe_sha256": request.get("recipe_sha256"),
        "training_code": verification["training_code"],
        "training_verification": verification,
        "training_seed": config["seed"],
        "training_device": config["policy"]["device"],
        "split": split,
        "files": {
            file.relative_to(checkpoint).as_posix(): sha256(file)
            for file in checkpoint.rglob("*")
            if file.is_file()
        },
        "compatibility": "Native dataset features preserved; simulator/controller semantics require an explicit verified adapter.",
    }
    if recipe.get("simulation"):
        from robogogogo_sdk.libero_profiles import PROFILE, definition

        if recipe["simulation"] != {"adapter": "lerobot-libero", "profile": PROFILE}:
            raise ValueError("Unknown native simulator binding in the training recipe")
        binding = definition(request["source"], read_json(checkpoint / "config.json"))
        write_json(root / "environment.json", binding)
        metadata.update(
            environment="environment.json",
            environment_sha256=sha256(root / "environment.json"),
            simulation=recipe["simulation"],
        )
    write_json(root / "external-checkpoint.json", metadata)
    offline_evidence = write_offline_evidence(
        root, metadata, steps=config["steps"], validation=validation
    )
    write_json(
        root / "result.json",
        {
            "status": "completed",
            "checkpoint": metadata["checkpoint"],
            "steps": config["steps"],
            "seed": config["seed"],
            "device": config["policy"]["device"],
            "offline_evidence": offline_evidence,
            "scope": "Public-data offline training; no physical task success is claimed.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    run(read_json(parser.parse_args().request))
