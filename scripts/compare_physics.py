"""Matched native PickPlace pilot; run from a qualified model-based environment.

Example: python scripts/compare_physics.py --output runs/physics-comparison --steps 4000
Outputs are local experiment artifacts. No demonstrations or RGB training inputs.
"""

import argparse
import copy
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument(
        "--evaluate-only", action="store_true", help="Evaluate already completed variants"
    )
    parser.add_argument(
        "--variants", nargs="+", choices=["sac-state", "sac-physics", "tdmpc2-physics"]
    )
    args = parser.parse_args()
    if args.steps < 1001:
        parser.error("Use at least 1001 interactions to exceed random warmup")
    from robogogogo.workbench.workflows.graph import presets
    from robogogogo_sdk.model_based import training_request as model_request
    from robogogogo_sdk.online import training_request as sac_request

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=args.evaluate_only)
    config = copy.deepcopy(next(p["config"] for p in presets() if p["id"] == "kinova-groceries"))
    config.update(max_steps=400, cameras=[])
    config["kwargs"]["reward_shaping"] = True
    variants = [
        ("sac-state", False, "sac"),
        ("sac-physics", True, "sac"),
        ("tdmpc2-physics", True, "tdmpc2"),
    ]
    if args.variants:
        variants = [v for v in variants if v[0] in args.variants]
    requests = {}
    for name, physical, algorithm in variants:
        environment = copy.deepcopy(config)
        environment["kwargs"]["physics"] = {
            "observations": physical,
            "mass_scale": 1,
            "friction_scale": 1,
        }
        constructor = model_request if algorithm == "tdmpc2" else sac_request
        request = constructor(
            environment,
            steps=args.steps,
            workers=1,
            seed=0,
            threads=1,
            learning_starts=1000,
            batch_size=256,
            buffer_size=10000,
            eval_every=args.steps,
            checkpoint_every=max(1000, args.steps // 2),
            eval_seeds=[200010, 200011, 200012],
        )
        requests[name] = request
        saved_request = root / (name + ".json")
        if args.evaluate_only:
            if json.loads(saved_request.read_text()) != request:
                raise ValueError("Saved comparison request differs from the declared protocol")
        else:
            saved_request.write_text(json.dumps(request, indent=2) + "\n")

    def train(variant):
        name, _, algorithm = variant
        started = time.time()
        module = "robopolicy.model_based" if algorithm == "tdmpc2" else "robopolicy.online"
        with (root / (name + ".log")).open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    module,
                    "--request",
                    str(root / (name + ".json")),
                    "--output",
                    str(root / name),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        return {"variant": name, "training_seconds": time.time() - started}

    if args.evaluate_only:
        timings = []
        for name, _, _ in variants:
            state = json.loads((root / name / "run.json").read_text())
            if state["status"] != "completed" or state["steps"] != args.steps:
                raise ValueError("Evaluation requires completed variants at the requested budget")
            timings.append(
                {"variant": name, "training_seconds": state["finished_at"] - state["started_at"]}
            )
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            timings = list(pool.map(train, variants))
    import torch
    from robogogogo.workbench.model_based_policy import ModelBasedActor
    from robogogogo.workbench.sac_policy import SACActor
    from robogogogo_sdk.physics import evaluation_cases

    from robopolicy.artifacts import read_json, sha256, write_json
    from robopolicy.online import checkpoint_folder, evaluate_model
    from robopolicy.releases import prepare_release

    torch.set_num_threads(1)
    results = []
    for timing, (name, physical, algorithm) in zip(timings, variants):
        run = root / name
        folder = checkpoint_folder(run)
        actor = ModelBasedActor(folder) if algorithm == "tdmpc2" else SACActor(folder)
        controller = actor.controller if algorithm == "tdmpc2" else actor.actor
        normalization = None if algorithm == "tdmpc2" else actor.normalization
        cases = []
        for case_spec in evaluation_cases(requests[name]["environment"]):
            case, environment = case_spec["name"], case_spec["config"]
            request = copy.deepcopy(requests[name])
            request.update(environment=environment, eval_seeds=[300010, 300011, 300012])
            report = evaluate_model(controller, request, actor.definition, normalization)
            report.update(
                runtime_versions=actor.definition["runtime_versions"],
                case=case,
                environment=environment,
                checkpoint_sha256=sha256(folder / "model.safetensors"),
            )
            write_json(run / ("physical-" + case + ".json"), report)
            cases.append(
                {
                    "case": case,
                    "successes": report["successes"],
                    "trials": len(report["trials"]),
                    "mean_return": report["mean_return"],
                    "physics": [r.get("physics") for r in report["trials"]],
                }
            )
        release = root / "releases" / name / "0.1.0"
        if release.exists():
            from robogogogo_sdk.model_releases import verify

            existing = verify(release)
            if existing["files"]["model.safetensors"]["sha256"] != sha256(
                folder / "model.safetensors"
            ):
                raise ValueError("Existing release belongs to another checkpoint")
        else:
            prepare_release(
                run,
                release,
                evidence=run / "evaluation.json",
                model_id="pickplace-" + name + "-pilot",
                version="0.1.0",
                license="apache-2.0",
            )
        state = read_json(run / "run.json")
        results.append(
            {
                **timing,
                "algorithm": algorithm,
                "physical_observations": physical,
                "steps": state["steps"],
                "updates": read_json(folder / "state.json")["updates"],
                "baseline": read_json(run / "baseline.json"),
                "evaluation": read_json(run / "evaluation.json"),
                "physical_cases": cases,
                "checkpoint_sha256": sha256(folder / "model.safetensors"),
            }
        )
        print(
            name,
            state["status"],
            [{k: v for k, v in case.items() if k != "physics"} for case in cases],
            flush=True,
        )
    write_json(
        root / "comparison.json",
        {
            "schema": "robopolicy-physics-pilot-v1",
            "status": "completed",
            "training_seeds": [0],
            "variants": [v[0] for v in variants],
            "interaction_budget_per_variant": args.steps,
            "scope": "Engineering pilot, one training seed; equal interactions, not equal compute or architecture. Native dense reward and privileged state. No task-learning or generalization conclusion from this budget.",
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
