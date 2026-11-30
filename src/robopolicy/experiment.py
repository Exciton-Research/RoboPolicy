"""Immutable, reproducible reference experiment; all outputs remain local."""

from pathlib import Path

from .artifacts import read_json, write_json
from .benchmark import collect
from .bridge import export_workflow
from .evaluate import evaluate
from .train import train


def experiment(
    output,
    *,
    seeds=(0, 1, 2),
    train_layouts=256,
    validation_layouts=32,
    layouts=32,
    steps=20000,
    device="auto",
):
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("Use distinct nonnegative training seeds")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "robopolicy-experiment-v1",
        "complete": False,
        "runs": [],
        "recipe": {
            "seeds": list(seeds),
            "train_layouts": train_layouts,
            "validation_layouts": validation_layouts,
            "evaluation_layouts": layouts,
            "steps": steps,
            "device": device,
        },
        "scope": "GoalBC reference integration test on a small two-instruction reaching task, not a foundation VLA evaluation.",
    }
    write_json(root / "experiment.json", report)
    collect(root / "data", train_layouts=train_layouts, validation_layouts=validation_layouts)
    for seed in seeds:
        print(f"[experiment] Training seed {seed}", flush=True)
        checkpoint = train(
            root / "data", root / f"train-seed{seed}", steps=steps, seed=seed, device=device
        )
        evaluation = evaluate(checkpoint, root / f"eval-seed{seed}", layouts=layouts)
        export_workflow(checkpoint, root / f"workflow-seed{seed}.json")
        report["runs"].append(
            {
                "seed": seed,
                "checkpoint": str(checkpoint.relative_to(root)),
                "model_sha256": evaluation["model_sha256"],
                "metrics": evaluation["metrics"],
                "training": read_json(checkpoint.parent.parent / "result.json"),
            }
        )
        write_json(root / "experiment.json", report)
    report["complete"] = True
    write_json(root / "experiment.json", report)
    return report
