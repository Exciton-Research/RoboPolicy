"""Native robomimic training/evaluation; imports no robogogogo code."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import numpy as np

from .artifacts import read_json, relative_file, sha256, write_json
from .finetune import check_robomimic_contract, lineage, parent_release
from .training import resolve_device
from .upstream import verify_training_request


def load_native_checkpoint(path):
    import torch

    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        spec = read_json(path.parent / "native-metadata.json")
        if spec.get("schema") != "robopolicy-robomimic-inference-v1":
            raise ValueError("Unsupported inference checkpoint metadata")
        return {
            **spec["native"],
            "config": json.dumps(spec["native"]["config"]),
            "model": {"nets": load_file(str(path))},
        }
    # Native metadata consists of JSON-compatible values and tensor state. Never
    # fall back to arbitrary pickle execution for an externally supplied model.
    return torch.load(path, map_location="cpu", weights_only=True)


def import_checkpoint(checkpoint, output):
    """Bundle a native checkpoint trained elsewhere, without a robogogogo import."""
    import shutil

    checkpoint = Path(checkpoint).expanduser().resolve()
    native = load_native_checkpoint(checkpoint)
    for key in ("config", "env_metadata", "shape_metadata", "model", "algo_name"):
        if key not in native:
            raise ValueError(f"Native checkpoint lacks {key}")
    config = json.loads(native["config"])
    env_meta = native["env_metadata"]
    if env_meta.get("type") != 1 or env_meta.get("env_version") != importlib.metadata.version(
        "robosuite"
    ):
        raise ValueError("Import requires a robosuite checkpoint matching the installed simulator")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(checkpoint, output / "model.pth")
    definition = {
        "schema": "robopolicy-robomimic-environment-v1",
        "env_metadata": env_meta,
        "shape_metadata": native["shape_metadata"],
        "observation_modalities": config["observation"]["modalities"]["obs"],
        "instruction": "Complete the native " + env_meta["env_name"] + " task.",
        "runtime_versions": {
            name: importlib.metadata.version(name) for name in ("robomimic", "robosuite", "mujoco")
        },
        "observation_scope": "Native checkpoint observations; object/scene features may expose privileged simulator state.",
    }
    write_json(output / "environment.json", definition)
    metadata = {
        "schema": "robopolicy-external-checkpoint-v1",
        "format": "robomimic-native",
        "backend": "robomimic",
        "backend_version": importlib.metadata.version("robomimic"),
        "checkpoint": "model.pth",
        "checkpoint_sha256": sha256(output / "model.pth"),
        "environment": "environment.json",
        "environment_sha256": sha256(output / "environment.json"),
        "policy_type": "External robomimic " + native["algo_name"],
        "language_conditioned": False,
        "source": {"repo_id": None, "revision": None, "license": None},
        "provenance_status": "Imported local native checkpoint; training data, original MuJoCo version and model license are unknown.",
        "scope": "Native task policy. Imported without a new training run or an inferred dataset/robot conversion.",
    }
    write_json(output / "external-checkpoint.json", metadata)
    return metadata


def verified_checkpoint(artifact):
    root = Path(artifact).expanduser().resolve()
    root = root.parent if root.is_file() else root
    metadata = read_json(root / "external-checkpoint.json")
    if metadata.get("format") not in {"robomimic-native", "robomimic-safetensors"}:
        raise ValueError("Expected a robomimic native artifact")
    checkpoint = relative_file(root, metadata["checkpoint"])
    if sha256(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("Native checkpoint changed")
    definition = relative_file(root, metadata["environment"])
    if sha256(definition) != metadata["environment_sha256"]:
        raise ValueError("Environment definition changed")
    if metadata["format"] == "robomimic-safetensors":
        native_metadata = relative_file(root, "native-metadata.json")
        if sha256(native_metadata) != metadata["native_metadata_sha256"]:
            raise ValueError("Native inference metadata changed")
    return root, metadata, checkpoint, read_json(definition)


def run(request):
    verify_training_request(request)
    import h5py
    import torch
    from robomimic.config import config_factory
    from robomimic.scripts.train import train

    recipe = request["recipe"]
    if importlib.metadata.version("robomimic") != recipe["backend_version"]:
        raise ValueError("robomimic version differs from the recipe")
    torch.set_num_threads(4)
    root = Path(request["output"])
    source = request["source"]
    dataset = relative_file(request["dataset"], source["filename"])
    config = config_factory(recipe["config"]["algo_name"])
    with config.values_unlocked():
        config.update(recipe["config"])
        steps = request["overrides"]["steps"] or recipe["steps"]
        epoch_steps = min(config.experiment.epoch_every_n_steps, steps)
        if steps % epoch_steps:
            raise ValueError(f"steps must be a multiple of {epoch_steps}")
        config.experiment.epoch_every_n_steps = epoch_steps
        config.train.num_epochs = steps // epoch_steps
        config.train.batch_size = request["overrides"]["batch_size"] or config.train.batch_size
        if request["overrides"].get("seed") is not None:
            config.train.seed = request["overrides"]["seed"]
        training_device = resolve_device(
            request["overrides"].get("device"),
            "cuda" if config.train.cuda else "cpu",
            cuda_available=torch.cuda.is_available(),
        )
        config.train.cuda = training_device == "cuda"
        config.train.data = [{"path": str(dataset)}]
        config.train.output_dir = str(root / "native-output")
        config.experiment.logging.log_wandb = False
        config.experiment.rollout.enabled = False
        config.experiment.save.epochs = [config.train.num_epochs]
    with h5py.File(dataset, "r") as data:
        env_meta = json.loads(data["data"].attrs["env_args"])
        if env_meta["env_version"] != importlib.metadata.version("robosuite"):
            raise ValueError("Dataset simulator version differs from installed robosuite")
        train_ids = sorted(x.decode() for x in data[f"mask/{config.train.hdf5_filter_key}"][:])
        validation_ids = sorted(
            x.decode() for x in data[f"mask/{config.train.hdf5_validation_filter_key}"][:]
        )
        if not train_ids or not validation_ids or set(train_ids) & set(validation_ids):
            raise ValueError("Dataset train/validation masks must be nonempty and disjoint")
        if config.algo_name in {"iql", "bcq", "cql", "td3_bc", "iris"}:
            validate_reward_data(data, train_ids + validation_ids)
    parent = parent_release(request)
    if parent:
        native = load_native_checkpoint(parent / "model.safetensors")
        check_robomimic_contract(native, env_meta, config.to_dict())
        # Only our own verified tensor/JSON export is materialized for the native
        # trainer. No externally supplied pickle or optimizer is restored.
        init_path = root / "initial-weights.pth"
        torch.save(native, init_path)
        with config.values_unlocked():
            config.experiment.ckpt_path = str(init_path)
    write_json(
        root / "split.json",
        {
            "train_episodes": train_ids,
            "validation_episodes": validation_ids,
            "rule": "Native published robomimic train/valid masks",
        },
    )
    write_json(root / "upstream-config.json", config.to_dict())
    device = torch.device(training_device)
    config.lock()
    # Call the native function: upstream main() catches exceptions without a failing exit code.
    train(config, device=device)
    candidates = list((root / "native-output").rglob(f"model_epoch_{config.train.num_epochs}.pth"))
    if len(candidates) != 1:
        raise ValueError("Native training did not produce exactly one final checkpoint")
    checkpoint = candidates[0]
    native = load_native_checkpoint(checkpoint)
    definition = {
        "schema": "robopolicy-robomimic-environment-v1",
        "env_metadata": native["env_metadata"],
        "shape_metadata": native["shape_metadata"],
        "observation_modalities": config.observation.modalities.obs.to_dict(),
        "instruction": "Complete the native " + env_meta["env_name"] + " task.",
        "runtime_versions": {
            name: importlib.metadata.version(name) for name in ("robomimic", "robosuite", "mujoco")
        },
        "observation_scope": "Native robomimic policy observations; object/scene fields may include privileged simulator state.",
    }
    write_json(root / "environment.json", definition)
    verification = verify_training_request(request)
    metadata = {
        "schema": "robopolicy-external-checkpoint-v1",
        "format": "robomimic-native",
        "backend": "robomimic",
        "backend_version": recipe["backend_version"],
        "checkpoint": str(checkpoint.relative_to(root)),
        "checkpoint_sha256": sha256(checkpoint),
        "environment": "environment.json",
        "environment_sha256": sha256(root / "environment.json"),
        "language_conditioned": False,
        "policy_type": recipe["name"],
        "source": source,
        "source_manifest_sha256": request["source_manifest_sha256"],
        "initialization": lineage(request),
        "recipe_sha256": request.get("recipe_sha256"),
        "training_code": verification["training_code"],
        "training_verification": verification,
        "training_seed": config.train.seed,
        "training_device": training_device,
        "scope": recipe["scope"],
    }
    write_json(root / "external-checkpoint.json", metadata)
    write_json(
        root / "result.json",
        {
            "status": "completed",
            "steps": steps,
            "seed": config.train.seed,
            "device": training_device,
            "checkpoint": metadata["checkpoint"],
            "scope": "Offline training only; run physical evaluation separately.",
        },
    )


def validate_reward_data(data, episodes):
    """Offline RL needs actual aligned rewards/terminal flags, not invented labels."""
    for episode in episodes:
        group = data[f"data/{episode}"]
        size = len(group["actions"])
        for key in ("rewards", "dones"):
            if key not in group:
                raise ValueError(f"Offline RL requires native {key} in {episode}")
            values = np.asarray(group[key])
            if values.size != size or not np.isfinite(values).all():
                raise ValueError(f"Offline RL requires aligned finite {key} in {episode}")
            if key == "dones" and not np.isin(values, [0, 1]).all():
                raise ValueError(f"Offline RL terminal flags must be zero or one in {episode}")


def evaluate(artifact, output, *, seeds, max_steps=400, device="cpu"):
    import torch
    from robomimic.utils import file_utils as fu

    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or any(type(s) is not int or s < 0 for s in seeds)
        or type(max_steps) is not int
        or max_steps < 1
    ):
        raise ValueError("Choose distinct nonnegative seeds and positive steps")
    _, metadata, checkpoint, definition = verified_checkpoint(artifact)
    for name, version in definition["runtime_versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Evaluation requires the original {name} version")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    native = load_native_checkpoint(checkpoint)
    policy, _ = fu.policy_from_checkpoint(ckpt_dict=native, device=torch.device(device))
    rows = []

    def save(status):
        successes = sum(row["success"] is True for row in rows)
        known = sum(row["success"] is not None for row in rows)
        result = {
            "schema": "robopolicy-native-evaluation-v1",
            "backend": "robomimic",
            "status": status,
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "environment_sha256": metadata["environment_sha256"],
            "requested_seeds": list(seeds),
            "step_cap": max_steps,
            "evaluator": "Native robomimic env.is_success()['task']",
            "successes": successes,
            "errors": sum(row["status"] == "error" for row in rows),
            "trials": rows,
            "success_rate": successes / len(seeds),
            "success_denominator": len(seeds),
            "known_outcome_success_rate": successes / known if known else None,
            "scope": metadata["scope"],
            "runtime_versions": definition["runtime_versions"],
        }
        write_json(output / "trials.json", rows)
        write_json(output / "evaluation.json", result)
        return result

    save("running")
    for seed in seeds:
        env = None
        row = {"seed": seed, "steps": 0, "success": None, "return": 0.0, "status": "error"}
        try:
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            env, _ = fu.env_from_checkpoint(ckpt_dict=native, render=False, render_offscreen=False)
            observation = env.reset()
            row["initial_state_sha256"] = hashlib.sha256(
                np.asarray(env.get_state()["states"]).tobytes()
            ).hexdigest()
            policy.start_episode()
            for step in range(max_steps):
                with torch.inference_mode():
                    action = np.asarray(policy(ob=observation))
                low, high = env.env.action_spec
                if action.shape != low.shape or not np.isfinite(action).all():
                    raise ValueError("Native policy returned an invalid action")
                observation, reward, done, _ = env.step(np.clip(action, low, high))
                if not np.isfinite(reward):
                    raise ValueError("Native environment returned a nonfinite reward")
                success = bool(env.is_success()["task"])
                row.update(
                    steps=step + 1, success=success, **{"return": row["return"] + float(reward)}
                )
                if success or done:
                    break
            row["status"] = "completed"
        except Exception as error:
            row.update(success=None, error=f"{type(error).__name__}: {error}")
        finally:
            if env is not None:
                try:
                    env.env.close()
                except Exception as error:
                    row.update(
                        status="error",
                        success=None,
                        error=f"Cleanup {type(error).__name__}: {error}",
                    )
            rows.append(row)
            save("running")
        print(
            f"[evaluate] seed {seed}: status={row['status']}, success={row['success']}, steps={row['steps']}",
            flush=True,
        )
    return save(
        "completed_with_errors" if any(row["status"] == "error" for row in rows) else "completed"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request")
    parser.add_argument("--artifact")
    parser.add_argument("--output")
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[200000, 200001, 200002, 200003, 200004]
    )
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    if args.request:
        run(read_json(args.request))
    elif args.artifact and args.output:
        result = evaluate(
            args.artifact, args.output, seeds=args.seeds, max_steps=args.steps, device=args.device
        )
        print(json.dumps(result, indent=2))
        if result["errors"]:
            parser.exit(
                1,
                f"Native evaluation recorded {result['errors']} errors; inspect {Path(args.output) / 'evaluation.json'}\n",
            )
    else:
        parser.error("Provide --request or --artifact and --output")
