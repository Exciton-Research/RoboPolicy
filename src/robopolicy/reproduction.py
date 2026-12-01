"""Public checkpoint re-evaluation with declared references and protocol differences."""

import importlib.metadata
import math
import os
import subprocess
import sys
from pathlib import Path

from .artifacts import read_json, sha256, write_json
from .pretrained import verified_pretrained
from .results import wilson_interval
from .training import code_identity

PUSHT_REFERENCE = {
    "id": "diffusion-pusht",
    "model": {
        "repo_id": "lerobot/diffusion_pusht",
        "revision": "046fc281b07dcb97b191aaf3d48b457347f3dabe",
    },
    "source": "https://huggingface.co/lerobot/diffusion_pusht/blob/046fc281b07dcb97b191aaf3d48b457347f3dabe/README.md",
    "published_training_code": "3c0a209f9fac4d2a57617e686a7f2a2309144ba2",
    "published_evaluation_source": "https://github.com/huggingface/lerobot/blob/3c0a209f9fac4d2a57617e686a7f2a2309144ba2/lerobot/scripts/eval.py#L418-L420",
    "tf32": True,
    "episodes": 500,
    "batch_size": 50,
    "seed": 1000,
    "step_cap": 300,
    "success_rate": 0.654,
    "avg_max_normalized_reward": 0.9551318575760519,
    "success_definition": "Native PushT success flag: geometric coverage > 0.95. Reward is coverage / 0.95, clipped to [0, 1]; reward >= 0.95 is not the success criterion.",
}


def reproduce_benchmark(
    benchmark,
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
    if benchmark == "smolvla-libero":
        from .libero import reproduce_libero

        return reproduce_libero(
            model,
            output,
            python=python,
            episodes=episodes,
            batch_size=batch_size,
            seed=seed,
            device=device,
            dry_run=dry_run,
            tf32=tf32,
            suite=suite,
            task_ids=task_ids,
            model_assets=model_assets,
            sim_assets=sim_assets,
        )
    if benchmark != PUSHT_REFERENCE["id"]:
        raise ValueError("Choose the diffusion-pusht public-checkpoint benchmark")
    if any(x is not None for x in (suite, task_ids, model_assets, sim_assets)):
        raise ValueError("LIBERO asset/task options require --benchmark smolvla-libero")
    episodes = 500 if episodes is None else episodes
    batch_size = 50 if batch_size is None else batch_size
    if any(type(x) is not int or x < 1 for x in (episodes, batch_size)) or batch_size > episodes:
        raise ValueError("Choose positive episode/batch counts with batch size <= episodes")
    if type(seed) is not int or not 0 <= seed < 2**32 - episodes:
        raise ValueError("Choose a nonnegative 32-bit seed range")
    if device not in {"cpu", "cuda"}:
        raise ValueError("Choose cpu or cuda for benchmark evaluation")
    if type(tf32) is not bool:
        raise ValueError("tf32 must be a boolean")
    data, source, digest = verified_pretrained(model, expected=PUSHT_REFERENCE["model"])
    output = Path(output).expanduser().absolute()
    if output.exists():
        raise ValueError("Benchmark outputs are immutable; choose a fresh directory")
    request = {
        "benchmark": PUSHT_REFERENCE,
        "model": str(data.parent),
        "model_source": source,
        "model_manifest_sha256": digest,
        "output": str(output),
        "episodes": episodes,
        "batch_size": batch_size,
        "seed": seed,
        "device": device,
        "tf32": tf32,
        "evaluation_code": code_identity(),
    }
    command = [
        str(Path(python or sys.executable).expanduser().absolute()),
        "-u",
        "-m",
        "robopolicy.reproduction",
        "--request",
        str(output / "request.json"),
    ]
    if dry_run:
        return {"schema": "robopolicy-reproduction-plan-v1", "request": request, "command": command}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "request.json", request)
    from .upstream import run_worker

    return run_worker(
        output,
        command,
        {"schema": "robopolicy-reproduction-run-v1", "status": "running", "command": command},
        log_name="evaluation.log",
    )


def compare_pusht(raw, request):
    tasks = raw.get("per_task", [])
    if len(tasks) != 1:
        raise ValueError("Expected exactly one native PushT task")
    metrics = tasks[0]["metrics"]
    flags, rewards = metrics["successes"], metrics["max_rewards"]
    count = request["episodes"]
    if len(flags) != count or len(rewards) != count or any(type(x) is not bool for x in flags):
        raise ValueError("Native benchmark returned incomplete or invalid episode outcomes")
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in rewards):
        raise ValueError("Native PushT rewards must be finite and in [0, 1]")
    successes = sum(flags)
    if raw["overall"]["n_success"] != successes:
        raise ValueError("Native aggregate and episode success outcomes differ")
    rate = successes / count
    matched = all(
        request[key] == PUSHT_REFERENCE[key] for key in ("episodes", "batch_size", "seed")
    )
    return {
        "schema": "robopolicy-reproduction-results-v1",
        "benchmark": "diffusion-pusht",
        "evidence_kind": "public-checkpoint-reevaluation",
        "reference": PUSHT_REFERENCE,
        "model_sha256": request["model_source"]["downloaded_files"]["model.safetensors"],
        "model_manifest_sha256": request["model_manifest_sha256"],
        "protocol": {
            "episodes": count,
            "batch_size": request["batch_size"],
            "seed_start": request["seed"],
            "step_cap": 300,
            "device": request["device"],
            "use_amp": False,
            "tf32": request.get("tf32", False),
            "published_math_mode_matched": request.get("tf32", False) == PUSHT_REFERENCE["tf32"],
            "use_async_envs": False,
            "published_episode_batch_seed_counts_matched": matched,
        },
        "metrics": {
            "successes": successes,
            "episodes": count,
            "success_rate": rate,
            "wilson_95_interval": wilson_interval(successes, count),
            "avg_max_normalized_reward": sum(rewards) / count,
            "success_rate_difference_from_reference": rate - PUSHT_REFERENCE["success_rate"],
        },
        "trials": [
            {"seed": request["seed"] + i, "success": flag, "max_normalized_reward": reward}
            for i, (flag, reward) in enumerate(zip(flags, rewards, strict=True))
        ],
        "limitations": [
            "Uses released weights; does not reproduce the 175k-update training run.",
            "Uses LeRobot 0.7.0 and installed runtime versions rather than the original training-era software; floating-point and physics differences may affect outcomes.",
            "Published episode/batch/seed counts are matched only when indicated; no automatic statistical equivalence claim is made.",
        ],
    }


def run(request):
    import torch

    from .training import resolve_device

    if importlib.metadata.version("lerobot") != "0.7.0":
        raise ValueError("Benchmark adapter requires LeRobot 0.7.0")
    resolve_device(request["device"], request["device"], cuda_available=torch.cuda.is_available())
    data, _, digest = verified_pretrained(request["model"], expected=PUSHT_REFERENCE["model"])
    if digest != request["model_manifest_sha256"]:
        raise ValueError("Benchmark model changed after evaluation was requested")
    output = Path(request["output"])
    native = output / "native-evaluation"
    command = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_eval",
        f"--policy.path={data}",
        "--env.type=pusht",
        f"--eval.n_episodes={request['episodes']}",
        f"--eval.batch_size={request['batch_size']}",
        "--eval.use_async_envs=false",
        f"--policy.device={request['device']}",
        "--policy.use_amp=false",
        f"--tf32={str(request.get('tf32', False)).lower()}",
        f"--seed={request['seed']}",
        f"--output_dir={native}",
    ]
    write_json(output / "native-command.json", command)
    scratch = output / "tmp"
    scratch.mkdir()
    subprocess.run(
        command,
        check=True,
        env={
            **os.environ,
            "SDL_VIDEODRIVER": "dummy",
            "SDL_AUDIODRIVER": "dummy",
            "TMPDIR": str(scratch),
        },
    )
    report = compare_pusht(read_json(native / "eval_info.json"), request)
    report["native_results_sha256"] = sha256(native / "eval_info.json")
    report["evaluation_code"] = request["evaluation_code"]
    report["runtime_versions"] = {
        name: importlib.metadata.version(name)
        for name in ("lerobot", "gym-pusht", "gymnasium", "pymunk", "torch", "diffusers")
    }
    write_json(output / "evaluation.json", report)
    write_json(
        output / "result.json",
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
