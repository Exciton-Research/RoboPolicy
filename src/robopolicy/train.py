"""Reference BC training with safe checkpoints and deterministic sampler resumption."""

import json
import os
import random
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .artifacts import read_json, sha256, verify_artifact, write_json
from .data import load_frames
from .model import GoalBC
from .training import code_identity


def choose_device(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Select cpu or an available CUDA GPU")
    return torch.device(device)


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def save_checkpoint(root, model, optimizer, sampler, *, config, processor, contract, state):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"step-{state['step']:07d}"
    temporary = root / f".pending-{uuid.uuid4().hex}"
    temporary.mkdir()
    try:
        save_file(
            {
                key: value.detach().cpu().contiguous().clone()
                for key, value in model.state_dict().items()
            },
            str(temporary / "model.safetensors"),
        )
        write_json(temporary / "config.json", config)
        write_json(temporary / "processor.json", processor)
        write_json(temporary / "environment.json", contract)
        opt = optimizer.state_dict()
        tensors = {"rng.sampler": sampler.get_state(), "rng.torch_cpu": torch.get_rng_state()}
        cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        for i in range(cuda_count):
            tensors[f"rng.cuda.{i}"] = torch.cuda.get_rng_state(i)
        scalar_state = {}
        for identity, values in opt["state"].items():
            scalar_state[str(identity)] = {}
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    tensors[f"optimizer.{identity}.{key}"] = value.detach().cpu().contiguous()
                else:
                    scalar_state[str(identity)][key] = value
        save_file(tensors, str(temporary / "optimizer.safetensors"))
        write_json(
            temporary / "trainer.json",
            {
                **state,
                "optimizer": {"state": scalar_state, "param_groups": opt["param_groups"]},
                "cuda_rng_count": cuda_count,
            },
        )
        (temporary / "MODEL_CARD.md").write_text(
            f"# GoalBC reference checkpoint\n\nSmall behavior-cloning baseline with RGB, robot proprioception and a bounded instruction vocabulary. Not a foundation VLA.\n\nDataset manifest SHA-256: `{config['dataset_sha256']}`\n\nNative contract SHA-256: `{config['contract_sha256']}`\n\nTraining step: {state['step']}; seed: {config['seed']}.\n\nNo held-out task performance is claimed until a separate physical evaluation is recorded.\n"
        )
        files = {path.name: sha256(path) for path in temporary.iterdir() if path.is_file()}
        write_json(
            temporary / "artifact.json", {"schema": "robopolicy-artifact-v1", "files": files}
        )
        temporary.rename(destination)
        write_json(root / "latest.json", {"checkpoint": destination.name, "step": state["step"]})
    except BaseException:
        # A pending directory is never advertised as a complete checkpoint.
        raise
    return destination


def verified_training_state(folder):
    manifest = verify_artifact(folder)
    if not {"trainer.json", "optimizer.safetensors"} <= manifest["files"].keys():
        raise ValueError("Resume requires inventoried trainer and optimizer state")
    state = read_json(Path(folder) / "trainer.json")
    if type(state.get("step")) is not int or state["step"] < 0:
        raise ValueError("Resume requires a nonnegative integer checkpoint step")
    return state


def restore_training(folder, model, optimizer, sampler):
    folder = Path(folder)
    state = verified_training_state(folder)
    model.load_state_dict(load_file(str(folder / "model.safetensors")))
    tensors = load_file(str(folder / "optimizer.safetensors"))
    opt = state["optimizer"]
    values = {int(key): value for key, value in opt["state"].items()}
    for name, tensor in tensors.items():
        if name.startswith("optimizer."):
            _, identity, key = name.split(".", 2)
            values[int(identity)][key] = tensor
    optimizer.load_state_dict({"state": values, "param_groups": opt["param_groups"]})
    sampler.set_state(tensors["rng.sampler"])
    torch.set_rng_state(tensors["rng.torch_cpu"])
    if state["cuda_rng_count"]:
        if not torch.cuda.is_available() or state["cuda_rng_count"] != torch.cuda.device_count():
            raise ValueError("Resume with the original CUDA device count")
        for i in range(state["cuda_rng_count"]):
            torch.cuda.set_rng_state(tensors[f"rng.cuda.{i}"], i)
    return state


def train(
    dataset,
    output,
    *,
    steps=20000,
    batch_size=128,
    learning_rate=0.0005,
    seed=0,
    device="auto",
    checkpoint_every=500,
    resume=None,
):
    from .benchmark import dataset_manifest

    if (
        any(type(value) is not int or value < 1 for value in (steps, batch_size, checkpoint_every))
        or type(learning_rate) not in (int, float)
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Use positive steps, batch size, checkpoint interval and learning rate")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use an integer training seed between 0 and 2^32-1")
    output = Path(output)
    if output.exists():
        raise ValueError("Training outputs are immutable; choose a fresh output directory")
    seed_everything(seed)
    device = choose_device(device)
    manifest_path, manifest = dataset_manifest(dataset)
    print("[train] Verifying episode hashes and reading training frames", flush=True)
    from robogogogo.workbench.datasets import inspect_dataset

    inspection = inspect_dataset(dataset)
    if not inspection["goalbc_ready"]:
        raise ValueError(inspection["training_note"])
    frames, processor, _ = load_frames(dataset, split="train")
    validation, _, _ = load_frames(dataset, split="validation", processor=processor)
    shape = list(frames["rgb"].shape[1:])
    config = {
        "schema": "robopolicy-checkpoint-v1",
        "architecture": "goalbc-tiny",
        "model": {
            "state_dim": frames["state"].shape[1],
            "action_dim": frames["action"].shape[1],
            "vocab_size": len(processor["vocabulary"]),
            "image_shape": shape,
        },
        "dataset_sha256": sha256(manifest_path),
        "contract_sha256": manifest["contract_sha256"],
        "seed": seed,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "initial_frame_fraction": 0.25,
        "training_device": str(device),
        "train_layout_seeds": sorted(
            {r["layout_seed"] for r in manifest["episodes"] if r["split"] == "train"}
        ),
        "validation_layout_seeds": sorted(
            {r["layout_seed"] for r in manifest["episodes"] if r["split"] == "validation"}
        ),
        "uses_privileged_state": inspection["state_uses_privileged_inputs"],
        "observation_scope": "Selected RGB camera, declared state vector and instruction tokens. State semantics are recorded in the dataset contract; no additional simulator info is passed to the learner.",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    model = GoalBC(**config["model"]).to(device)
    with torch.no_grad():
        model.state_mean.copy_(frames["state"].mean(0))
        model.state_std.copy_(frames["state"].std(0).clamp(min=0.001))
        low, high = (
            torch.tensor(manifest["contract"]["action_low"]),
            torch.tensor(manifest["contract"]["action_high"]),
        )
        model.action_center.copy_((high + low) / 2)
        model.action_scale.copy_((high - low) / 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    sampler = torch.Generator().manual_seed(seed)
    start = 0
    if resume:
        verified_training_state(resume)
        previous = read_json(Path(resume) / "config.json")
        if previous != config:
            raise ValueError(
                "Resume requires the same dataset, model, seed, batch size and optimizer settings"
            )
        start = restore_training(resume, model, optimizer, sampler)["step"]
        if steps <= start:
            raise ValueError("Target steps must exceed the resumed step")
    training_code = code_identity()
    resume_identity = sha256(Path(resume) / "artifact.json") if resume else None
    output.mkdir(parents=True, exist_ok=False)
    run_metadata = {
        "schema": "robopolicy-training-v1",
        "configuration": config,
        "device": str(device),
        "target_steps": steps,
        "resume_from_step": start,
        "training_transitions": len(frames["rgb"]),
        "validation_transitions": len(validation["rgb"]),
        "completed_steps": start,
        "training_code": training_code,
        "resume_artifact_sha256": resume_identity,
        "status": "running",
    }
    write_json(output / "run.json", run_metadata)
    started = time.monotonic()
    checkpoint = None
    try:
        frames = {key: value.to(device) for key, value in frames.items()}
        validation = {key: value.to(device) for key, value in validation.items()}
        with (output / "metrics.jsonl").open("x") as log:
            initial_pool = frames["initial"].nonzero().flatten()
            for step in range(start + 1, steps + 1):
                model.train()
                indices = torch.randint(len(frames["rgb"]), (batch_size,), generator=sampler).to(
                    device
                )
                initial_count = batch_size // 4
                indices[:initial_count] = initial_pool[
                    torch.randint(len(initial_pool), (initial_count,), generator=sampler).to(device)
                ]
                prediction = model(
                    frames["rgb"][indices], frames["state"][indices], frames["tokens"][indices]
                )
                loss = torch.nn.functional.mse_loss(prediction, frames["action"][indices])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
                optimizer.step()
                run_metadata["completed_steps"] = step
                if step == 1 or step % 100 == 0 or step == steps:
                    model.eval()
                    total, count = 0.0, 0
                    with torch.inference_mode():
                        for first in range(0, len(validation["rgb"]), 512):
                            sl = slice(first, first + 512)
                            pred = model(
                                validation["rgb"][sl],
                                validation["state"][sl],
                                validation["tokens"][sl],
                            )
                            total += float(
                                torch.nn.functional.mse_loss(
                                    pred, validation["action"][sl], reduction="sum"
                                )
                            )
                            count += pred.numel()
                    row = {
                        "step": step,
                        "train_mse": float(loss.detach()),
                        "validation_mse": total / count,
                        "wall_seconds": round(time.monotonic() - started, 2),
                    }
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    print(
                        f"[train] {step}/{steps} · train MSE {row['train_mse']:.5f} · validation MSE {row['validation_mse']:.5f} · {row['wall_seconds']:.1f}s",
                        flush=True,
                    )
                if step % checkpoint_every == 0 or step == steps:
                    checkpoint = save_checkpoint(
                        output / "checkpoints",
                        model,
                        optimizer,
                        sampler,
                        config=config,
                        processor=processor,
                        contract=manifest["contract"],
                        state={
                            "step": step,
                            "training_code": training_code,
                            "resume_artifact_sha256": resume_identity,
                        },
                    )
                    print(f"[train] Saved checkpoint at step {step}", flush=True)
        write_json(
            output / "result.json",
            {
                "status": "completed",
                "steps": steps,
                "checkpoint": str(checkpoint.relative_to(output)),
                "scope": "Training/validation action prediction only. Run a separate fresh physical evaluation.",
            },
        )
        run_metadata["status"] = "completed"
        return checkpoint
    except BaseException as error:
        run_metadata.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        run_metadata["wall_seconds"] = round(time.monotonic() - started, 2)
        run_metadata["checkpoint"] = str(checkpoint.relative_to(output)) if checkpoint else None
        write_json(output / "run.json", run_metadata)
