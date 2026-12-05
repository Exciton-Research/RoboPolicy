"""Evaluate a GoalBC checkpoint on its recorded native task, with held-out seeds."""

from dataclasses import replace
from pathlib import Path

from .artifacts import contract_hash, sha256, write_json


def dataset_binding(dataset, model, *, instruction=None, max_steps=400):
    from robogogogo.workbench.contracts import TaskConfig
    from robogogogo.workbench.datasets import inspect_dataset
    from robogogogo_sdk.datasets import read_dataset_manifest

    directory = Path(dataset)
    directory = directory.parent if directory.is_file() else directory
    inspection = inspect_dataset(directory)
    manifest = read_dataset_manifest(directory)
    if (
        inspection["dataset_sha256"] != model.config["dataset_sha256"]
        or manifest["contract_sha256"] != model.config["contract_sha256"]
        or contract_hash(manifest["contract"]) != model.config["contract_sha256"]
    ):
        raise ValueError(
            "Use the exact dataset and observation/action contract used to train this checkpoint"
        )
    instructions = sorted({row["instruction"] for row in manifest["episodes"]})
    if instruction is None:
        if len(instructions) != 1:
            raise ValueError(
                "This dataset has multiple instructions; select --instruction explicitly"
            )
        instruction = instructions[0]
    if instruction not in instructions:
        raise ValueError("Instruction is outside this checkpoint's dataset")
    config = TaskConfig.from_dict(inspection["environment"])
    kwargs = dict(config.kwargs)
    if "max_steps" in kwargs:
        kwargs["max_steps"] = max_steps
    # ColorReach's goal changes its evaluator; an instruction string alone must
    # never silently keep the first recorded target.
    if config.task == "robogogogo.environments.color_reach:RoboGoGoGoColorReach-v0":
        from .benchmark import GOALS

        kwargs["target_color"] = next(color for color, text in GOALS.items() if text == instruction)
    return replace(config, instruction=instruction, max_steps=max_steps, kwargs=kwargs)


def evaluate_native(
    checkpoint,
    dataset,
    output,
    *,
    layouts=3,
    seed_start=200000,
    max_steps=400,
    instruction=None,
    device="cpu",
    allow_seen_seeds=False,
):
    from robogogogo.workbench.backends import make_environment
    from robogogogo.workbench.episodes import Episode, EpisodeWriter
    from robogogogo.workbench.report import create_report

    from .policy import Policy
    from .training import code_identity

    if (
        type(layouts) is not int
        or not 1 <= layouts <= 256
        or type(seed_start) is not int
        or seed_start < 0
        or type(max_steps) is not int
        or not 1 <= max_steps <= 10000
    ):
        raise ValueError("Choose 1–256 layouts, nonnegative seeds and 1–10000 steps")
    model = Policy(checkpoint, device=device)
    config = dataset_binding(dataset, model, instruction=instruction, max_steps=max_steps)
    seeds = list(range(seed_start, seed_start + layouts))
    seen = set(model.config["train_layout_seeds"]) | set(model.config["validation_layout_seeds"])
    if seen & set(seeds) and not allow_seen_seeds:
        raise ValueError("Evaluation seeds overlap training/validation; choose held-out seeds")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    summary = dict(
        schema="robogogogo-workbench-run-v1",
        origin="simulation",
        complete=False,
        policy="robopolicy-goalbc",
        tasks=[config.to_dict()],
        seeds=seeds,
        episodes=rows,
    )
    report = dict(
        schema="robopolicy-goalbc-native-evaluation-v1",
        complete=False,
        model_sha256=model.metadata["model_sha256"],
        dataset_sha256=model.config["dataset_sha256"],
        contract_sha256=model.config["contract_sha256"],
        environment=config.to_dict(),
        seeds=seeds,
        step_cap=max_steps,
        seen_seeds_allowed=allow_seen_seeds,
        trials=rows,
        evaluation_code=code_identity(),
        scope="GoalBC native task evaluation on declared layout seeds. No cross-task, cross-robot, open-vocabulary or sim-to-real claim.",
    )

    def save():
        write_json(output / "summary.json", summary)
        write_json(output / "evaluation.json", report)

    save()
    try:
        for seed in seeds:
            environment, writer = None, None
            row = dict(
                seed=seed,
                steps=0,
                success=None,
                total_reward=0.0,
                episode=None,
                status="error",
                error=None,
            )
            try:
                environment = make_environment(config)
                observation = environment.reset(seed)
                model.validate_environment(environment.spec.to_dict())
                writer = EpisodeWriter(
                    output,
                    environment.spec,
                    observation,
                    seed=seed,
                    policy={
                        "name": "robopolicy-goalbc",
                        "runtime": {
                            **model.metadata,
                            "effective_instruction": config.instruction,
                            "uses_privileged_state": model.metadata["uses_privileged_state"],
                        },
                    },
                )
                for _ in range(max_steps):
                    action = model.predict(
                        rgb=observation.images[model.processor["camera"]],
                        state=observation.state,
                        instruction=config.instruction,
                    )
                    result = environment.step(action)
                    writer.append(action, result)
                    row.update(
                        steps=row["steps"] + 1,
                        success=result.success,
                        total_reward=row["total_reward"] + result.reward,
                    )
                    observation = result.observation
                    if result.terminated or result.truncated:
                        row["status"] = "terminated" if result.terminated else "truncated"
                        break
                if row["status"] == "error":
                    row["status"] = "step_cap"
            except Exception as error:
                row.update(status="error", error=f"{type(error).__name__}: {error}")
            except (KeyboardInterrupt, SystemExit) as error:
                row.update(status="interrupted", error=type(error).__name__)
                raise
            finally:
                try:
                    if writer is not None and writer.results:
                        archive = output / f"seed-{seed:06d}.zip"
                        writer.save(archive, end_reason=row["status"])
                        episode = Episode(archive)
                        row.update(
                            episode=archive.name,
                            episode_sha256=sha256(archive),
                            steps=episode.steps,
                        )
                except Exception as error:
                    row.update(
                        status="error", error=f"Artifact error: {type(error).__name__}: {error}"
                    )
                finally:
                    for resource in (writer, environment):
                        try:
                            if resource is not None:
                                resource.close()
                        except Exception as error:
                            row.update(status="error", error=f"Cleanup error: {error}")
                    rows.append(row)
                    save()
            print(
                f"[evaluate-native] seed={seed} success={row['success']} steps={row['steps']} error={row['error']}",
                flush=True,
            )
    finally:
        errors = sum(row["error"] is not None for row in rows)
        successes = sum(row["success"] is True and row["error"] is None for row in rows)
        report.update(
            complete=len(rows) == layouts
            and not any(row["status"] == "interrupted" for row in rows),
            errors=errors,
            successes=successes,
            success_rate=successes / len(rows) if rows else None,
        )
        summary.update(complete=report["complete"], errors=errors)
        save()
    create_report(output, output / "report.html", camera_samples=24)
    return report
