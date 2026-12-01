"""Pinned LIBERO simulator assets and evaluation protocol, independent of simulator imports."""

import math
from pathlib import Path

from .artifacts import read_json, relative_file, sha256, write_json

LIBERO_MODEL = {
    "repo_id": "lerobot/smolvla_libero",
    "revision": "1611e7bf8e0769ca05e39c7604fdee32a96dd82d",
}
LIBERO_DATASET = {
    "repo_id": "lerobot/libero",
    "revision": "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4",
}
LIBERO_ASSETS = {
    "repo_id": "lerobot/libero-assets",
    "revision": "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6",
}
VLM_ASSETS = {
    "repo_id": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "revision": "4cde9d208e19519c36917aa170fffc7e381aa0ad",
}
LIBERO_SUITES = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
LIBERO_RENAME = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


def inspect_simulator_assets(benchmark="libero"):
    if benchmark != "libero":
        raise ValueError("Choose the libero simulator asset set")
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(
        LIBERO_ASSETS["repo_id"], revision=LIBERO_ASSETS["revision"], files_metadata=True
    )
    files = []
    for item in info.siblings:
        path = Path(item.rfilename)
        if any(part.startswith(".") for part in path.parts):
            continue
        if path.suffix.lower() not in {".xml", ".obj", ".mtl", ".msh", ".stl", ".png", ".jpg"}:
            continue
        relative_file(Path("."), item.rfilename)
        files.append(
            {
                "path": item.rfilename,
                "bytes": item.size,
                "sha256": getattr(getattr(item, "lfs", None), "sha256", None),
            }
        )
    if not files or any(item["bytes"] is None for item in files):
        raise ValueError("Cannot establish simulator asset size")
    return {
        "schema": "robopolicy-simulator-assets-v1",
        "benchmark": benchmark,
        "repo_id": LIBERO_ASSETS["repo_id"],
        "revision": info.sha,
        "license": (info.card_data or {}).get("license"),
        "files": files,
        "selected_bytes": sum(item["bytes"] for item in files),
    }


def download_simulator_assets(output, *, benchmark="libero", max_gb=0.6):
    from huggingface_hub import snapshot_download

    output = Path(output).expanduser()
    if output.exists():
        raise ValueError("Simulator asset downloads are immutable; choose a fresh output")
    if not math.isfinite(max_gb) or max_gb <= 0:
        raise ValueError("Choose a positive finite simulator asset budget")
    report = inspect_simulator_assets(benchmark)
    if report["selected_bytes"] > max_gb * 1e9:
        raise ValueError("Simulator assets exceed --max-gb")
    output.mkdir(parents=True)
    report["complete"] = False
    write_json(output / "simulator-assets.json", report)
    print(
        f"[assets] {report['repo_id']}@{report['revision']} · {report['selected_bytes'] / 1e6:.1f} MB",
        flush=True,
    )
    snapshot_download(
        report["repo_id"],
        repo_type="dataset",
        revision=report["revision"],
        allow_patterns=[item["path"] for item in report["files"]],
        local_dir=output / "data",
        max_workers=4,
    )
    report["downloaded_files"] = {}
    for item in report["files"]:
        digest = sha256(relative_file(output / "data", item["path"]))
        if item["sha256"] and item["sha256"] != digest:
            raise ValueError(f"Simulator asset checksum differs: {item['path']}")
        report["downloaded_files"][item["path"]] = digest
    report["complete"] = True
    write_json(output / "simulator-assets.json", report)
    return report


def verified_simulator_assets(path):
    root = Path(path).expanduser().resolve()
    report = read_json(root / "simulator-assets.json")
    if (
        report.get("schema") != "robopolicy-simulator-assets-v1"
        or report.get("complete") is not True
        or report.get("benchmark") != "libero"
        or not report.get("downloaded_files")
    ):
        raise ValueError("Expected a completed LIBERO simulator asset download")
    if any(report.get(key) != value for key, value in LIBERO_ASSETS.items()):
        raise ValueError("LIBERO simulator asset revision differs from the protocol pin")
    names = [item["path"] for item in report.get("files", [])]
    if len(names) != len(set(names)) or set(names) != set(report["downloaded_files"]):
        raise ValueError("Simulator asset inventory is incomplete or duplicated")
    for name, expected in report["downloaded_files"].items():
        if sha256(relative_file(root / "data", name)) != expected:
            raise ValueError(f"Simulator asset changed: {name}")
    return root / "data", report, sha256(root / "simulator-assets.json")


def reproduce_libero(
    model,
    output,
    *,
    python=None,
    episodes=None,
    batch_size=None,
    seed=1000,
    device="cuda",
    dry_run=False,
    tf32=True,
    suite=None,
    task_ids=None,
    model_assets=None,
    sim_assets=None,
):
    import sys

    from .pretrained import verified_pretrained
    from .training import code_identity
    from .upstream import run_worker

    suite = suite or "libero_spatial"
    task_ids = list(range(10)) if task_ids is None else task_ids
    episodes = 10 if episodes is None else episodes
    batch_size = 1 if batch_size is None else batch_size
    if suite not in LIBERO_SUITES or not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("Choose a supported suite and distinct task IDs")
    if any(type(i) is not int or not 0 <= i < 10 for i in task_ids):
        raise ValueError("LIBERO task IDs must be integers in [0, 9]")
    if any(type(x) is not int or x < 1 for x in (episodes, batch_size)) or batch_size > episodes:
        raise ValueError("Choose positive episode/batch counts with batch size <= episodes")
    if type(seed) is not int or not 0 <= seed < 2**32 - episodes:
        raise ValueError("Choose a nonnegative 32-bit seed range")
    if device not in {"cpu", "cuda"} or type(tf32) is not bool:
        raise ValueError("Choose cpu/cuda and a boolean TF32 setting")
    if not model_assets or not sim_assets:
        raise ValueError("LIBERO requires verified --model-assets and --sim-assets")
    data, source, digest = verified_pretrained(model, expected=LIBERO_MODEL)
    assets_data, assets_source, assets_digest = verified_pretrained(
        model_assets, assets_only=True, expected=VLM_ASSETS
    )
    sim_data, sim_source, sim_digest = verified_simulator_assets(sim_assets)
    output = Path(output).expanduser().absolute()
    if output.exists():
        raise ValueError("Benchmark outputs are immutable; choose a fresh directory")
    request = {
        "benchmark": "smolvla-libero",
        "suite": suite,
        "task_ids": task_ids,
        "episodes": episodes,
        "batch_size": batch_size,
        "seed": seed,
        "device": device,
        "tf32": tf32,
        "output": str(output),
        "pretrained": {
            "path": str(data.parent),
            "source": source,
            "source_manifest_sha256": digest,
        },
        "model_assets": {
            "path": str(assets_data.parent),
            "source": assets_source,
            "source_manifest_sha256": assets_digest,
        },
        "sim_assets": {
            "path": str(sim_data.parent),
            "source": sim_source,
            "source_manifest_sha256": sim_digest,
        },
        "evaluation_code": code_identity(),
    }
    command = [
        str(Path(python or sys.executable).expanduser().absolute()),
        "-u",
        "-m",
        "robopolicy.libero_backend",
        "--request",
        str(output / "request.json"),
    ]
    if dry_run:
        return {"schema": "robopolicy-reproduction-plan-v1", "request": request, "command": command}
    output.mkdir(parents=True)
    write_json(output / "request.json", request)
    return run_worker(
        output,
        command,
        {"schema": "robopolicy-reproduction-run-v1", "status": "running", "command": command},
        log_name="evaluation.log",
    )


def compare_libero(raw, request, tasks):
    from .results import wilson_interval

    expected = set(request["task_ids"])
    observed = set()
    results = []
    for task in raw.get("per_task", []):
        task_id = task["task_id"]
        if (
            task.get("task_group") != request["suite"]
            or task_id not in expected
            or task_id in observed
        ):
            raise ValueError("Unexpected or duplicate native LIBERO task")
        observed.add(task_id)
        flags = task["metrics"]["successes"]
        if len(flags) != request["episodes"] or any(type(x) is not bool for x in flags):
            raise ValueError("Incomplete or invalid native LIBERO success outcomes")
        results.append(
            {
                **tasks[str(task_id)],
                "task_id": task_id,
                "successes": sum(flags),
                "episodes": len(flags),
                "trials": [
                    {"episode_index": i, "seed": request["seed"] + i, "success": flag}
                    for i, flag in enumerate(flags)
                ],
            }
        )
    if observed != expected:
        raise ValueError("Native LIBERO evaluation omitted requested tasks")
    successes = sum(task["successes"] for task in results)
    count = len(expected) * request["episodes"]
    if raw["overall"]["n_success"] != successes:
        raise ValueError("Native aggregate and episode outcomes differ")
    return {
        "schema": "robopolicy-reproduction-results-v1",
        "benchmark": "smolvla-libero",
        "evidence_kind": "public-checkpoint-reevaluation",
        "reference": {
            "model": LIBERO_MODEL,
            "source": "https://huggingface.co/lerobot/smolvla_libero",
            "published_success_rate": None,
        },
        "model_sha256": request["pretrained"]["source"]["downloaded_files"]["model.safetensors"],
        "model_manifest_sha256": request["pretrained"]["source_manifest_sha256"],
        "simulator_assets_manifest_sha256": request["sim_assets"]["source_manifest_sha256"],
        "protocol": {
            "suite": request["suite"],
            "task_ids": request["task_ids"],
            "episodes_per_task": request["episodes"],
            "batch_size": request["batch_size"],
            "seed_start": request["seed"],
            "step_cap": LIBERO_SUITES[request["suite"]],
            "hard_reset": True,
            "fixed_initial_states": True,
            "action_mode": "relative",
            "control_hz": 20,
            "image_resolution": [256, 256],
            "native_camera_rotation_degrees": 180,
            "rename_map": LIBERO_RENAME,
            "n_action_steps": 10,
            "device": request["device"],
            "tf32": request["tf32"],
            "use_amp": False,
        },
        "metrics": {
            "successes": successes,
            "episodes": count,
            "success_rate": successes / count,
            "wilson_95_interval": wilson_interval(successes, count),
        },
        "tasks": sorted(results, key=lambda x: x["task_id"]),
        "limitations": [
            "Released checkpoint reevaluation, not a training reproduction.",
            "One selected suite is not the full four-suite 400-episode protocol.",
            "Task text is supplied; this does not isolate causal instruction following.",
            "The public model card declares no numerical reference success rate.",
        ],
    }
