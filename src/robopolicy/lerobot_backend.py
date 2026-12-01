"""Optional LeRobot backend. Uses native configs, trainer, processors and checkpoints."""

import argparse
import copy
import importlib.metadata
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .artifacts import read_json, sha256, write_json
from .finetune import check_lerobot_contract, lineage, parent_release
from .training import resolve_device


def episode_split(rows, selected, fraction):
    if not 0 < fraction < 1:
        raise ValueError("Use a held-out episode fraction between zero and one")
    by_id = {row["episode_index"]: row for row in rows}
    selected = list(sorted(by_id)) if selected is None else selected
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
        rows.extend(pq.read_table(file, columns=["episode_index", "tasks"]).to_pylist())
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
    }
    write_json(output.parent / "split.json", report)
    return report


def run(request):
    import torch

    version = importlib.metadata.version("lerobot")
    recipe = request["recipe"]
    if version != recipe["backend_version"]:
        raise ValueError(f"Recipe requires LeRobot {recipe['backend_version']}, found {version}")
    root = Path(request["output"])
    config = copy.deepcopy(recipe["config"])
    parent = parent_release(request)
    if parent:
        check_lerobot_contract(parent, request["source"], config["policy"])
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
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_train",
            "--config_path",
            str(root / "upstream-config.json"),
            *(
                [
                    f"--policy.path={parent}",
                    f"--policy.device={config['policy']['device']}",
                    "--policy.push_to_hub=false",
                ]
                if parent
                else []
            ),
        ],
        check=True,
        env=env,
    )
    checkpoint = root / "native-output/checkpoints/last/pretrained_model"
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError("Trainer returned without a complete native checkpoint")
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
        "recipe_sha256": request.get("recipe_sha256"),
        "training_code": request.get("training_code"),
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
    write_json(root / "external-checkpoint.json", metadata)
    write_json(
        root / "result.json",
        {
            "status": "completed",
            "checkpoint": metadata["checkpoint"],
            "steps": config["steps"],
            "seed": config["seed"],
            "device": config["policy"]["device"],
            "scope": "Public-data offline training; no physical task success is claimed.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    run(read_json(parser.parse_args().request))
