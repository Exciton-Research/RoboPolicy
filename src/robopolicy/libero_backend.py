"""Version-bound, local-only native LIBERO evaluator worker."""

import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path

from .artifacts import read_json, sha256, write_json
from .libero import LIBERO_RENAME, compare_libero, verified_simulator_assets


def prepare_simulator(request):
    import base64

    import numpy as np
    import torch

    if importlib.metadata.version("hf-libero") != "0.1.5":
        raise ValueError("LIBERO bootstrap requires hf-libero 0.1.5")
    root = Path(request["output"])
    data, _, digest = verified_simulator_assets(request["sim_assets"]["path"])
    if digest != request["sim_assets"]["source_manifest_sha256"]:
        raise ValueError("Simulator assets changed after evaluation was requested")
    package = (
        Path(next(iter(importlib.util.find_spec("libero").submodule_search_locations))) / "libero"
    )
    config_dir = root / "libero-config"
    config_dir.mkdir()
    states_dir = root / "initial-states"
    write_json(
        config_dir / "config.yaml",
        {
            "benchmark_root": str(package),
            "bddl_files": str(package / "bddl_files"),
            "init_states": str(states_dir),
            "datasets": str(root / "datasets"),
            "assets": str(data),
        },
    )
    os.environ.update(LIBERO_CONFIG_PATH=str(config_dir), LEROBOT_SIM_REQUIRE_NUMPY="1")
    import libero.libero as libero

    # hf-libero 0.1.5 ignores config.assets in get_assets_path(). Set its cache
    # before constructing any objects, avoiding its unpinned implicit download.
    libero._assets_path_cache = str(data)
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[request["suite"]]()
    distribution = importlib.metadata.distribution("hf-libero")
    inventory = {str(f.locate().resolve()): f for f in distribution.files}
    tasks = {}
    for task_id in request["task_ids"]:
        task = suite.tasks[task_id]
        original = package / "init_files" / task.problem_folder / task.init_states_file
        entry = inventory.get(str(original.resolve()))
        digest = sha256(original)
        if not entry or not entry.hash or entry.hash.mode != "sha256":
            raise ValueError("Initial state is absent from hf-libero package checksums")
        if base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=") != entry.hash.value:
            raise ValueError("Installed LIBERO initial state changed")
        # Only numerical NumPy reconstruction is allowed; never use unrestricted pickle.
        allowed = [
            (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            np.ndarray,
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
        ]
        with torch.serialization.safe_globals(allowed):
            states = np.asarray(torch.load(original, map_location="cpu", weights_only=True))
        if states.ndim != 2 or states.dtype.kind not in "fi" or not np.isfinite(states).all():
            raise ValueError("Expected finite numerical initial-state matrix")
        converted = states_dir / task.problem_folder / (task.init_states_file + ".npy")
        converted.parent.mkdir(parents=True, exist_ok=True)
        np.save(converted, states, allow_pickle=False)
        bddl = package / "bddl_files" / task.problem_folder / task.bddl_file
        tasks[str(task_id)] = {
            "name": task.name,
            "instruction": task.language,
            "bddl_sha256": sha256(bddl),
            "initial_state_source_sha256": digest,
            "initial_states_sha256": sha256(converted),
            "initial_state_count": len(states),
        }
    write_json(root / "tasks.json", tasks)
    return tasks


def run(request):
    if importlib.metadata.version("lerobot") != "0.7.0":
        raise ValueError("LIBERO adapter requires LeRobot 0.7.0")
    root = Path(request["output"])
    print("[libero] Verifying local policy, tokenizer and simulator inputs", flush=True)
    scratch = root / "tmp"
    scratch.mkdir()
    os.environ.update(
        TMPDIR=str(scratch),
        MUJOCO_GL="egl",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    from .lerobot_backend import prepare_public_initialization

    config = {
        "policy": {
            "type": "smolvla",
            "device": request["device"],
            "use_amp": False,
            "push_to_hub": False,
        }
    }
    prepare_public_initialization(request, root, config)
    tasks = prepare_simulator(request)
    print(
        f"[libero] Prepared {len(tasks)} task definitions and numerical initial-state banks",
        flush=True,
    )
    native = root / "native-evaluation"
    command = [
        "lerobot_eval",
        f"--policy.path={root / 'initial-model'}",
        "--env.type=libero",
        f"--env.task={request['suite']}",
        f"--env.task_ids={request['task_ids']}",
        "--env.max_parallel_tasks=1",
        "--env.observation_height=256",
        "--env.observation_width=256",
        "--env.hard_reset=true",
        "--env.init_states=true",
        f"--eval.n_episodes={request['episodes']}",
        f"--eval.batch_size={request['batch_size']}",
        "--eval.use_async_envs=false",
        f"--policy.device={request['device']}",
        "--policy.use_amp=false",
        f"--tf32={str(request['tf32']).lower()}",
        f"--seed={request['seed']}",
        f"--output_dir={native}",
        f"--rename_map={__import__('json').dumps(LIBERO_RENAME)}",
    ]
    write_json(root / "native-command.json", command)
    sys.argv = command
    print("[libero] Loading native evaluator (first import can take several minutes)", flush=True)
    from lerobot.scripts.lerobot_eval import main

    main()
    descriptions_path = native / "task_descriptions.json"
    descriptions = read_json(descriptions_path)
    for task_id, task in tasks.items():
        if descriptions.get(f"{request['suite']}_{task_id}") != task["instruction"]:
            raise ValueError("Native rollout instruction differs from the requested task")
    report = compare_libero(read_json(native / "eval_info.json"), request, tasks)
    report["native_task_descriptions_sha256"] = sha256(descriptions_path)
    report["native_results_sha256"] = sha256(native / "eval_info.json")
    report["evaluation_code"] = request["evaluation_code"]
    report["runtime_versions"] = {
        name: importlib.metadata.version(name)
        for name in (
            "lerobot",
            "hf-libero",
            "robosuite",
            "mujoco",
            "torch",
            "numpy",
            "transformers",
        )
    }
    write_json(root / "evaluation.json", report)
    write_json(
        root / "result.json",
        {
            "status": "completed",
            "metrics": report["metrics"],
            "evidence_kind": report["evidence_kind"],
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    run(read_json(parser.parse_args().request))
