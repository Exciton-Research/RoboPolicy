"""Matched-layout physical trials with fixed/swapped-instruction controls."""

from pathlib import Path

from .artifacts import write_json
from .benchmark import GOALS, make_environment, observation_hash
from .policy import Policy


def evaluate(
    checkpoint,
    output,
    *,
    layouts=32,
    seed_start=200000,
    device="cpu",
    modes=("goal", "fixed-red", "swapped"),
    max_steps=400,
    allow_seen_seeds=False,
):
    from robogogogo.workbench.episodes import Episode, EpisodeWriter

    if (
        layouts < 1
        or seed_start < 0
        or not modes
        or len(modes) != len(set(modes))
        or not set(modes) <= {"goal", "fixed-red", "swapped"}
    ):
        raise ValueError("Use positive layouts, nonnegative seeds and goal/fixed-red/swapped modes")
    model = Policy(checkpoint, device=device)
    seeds = list(range(seed_start, seed_start + layouts))
    seen = set(model.config["train_layout_seeds"]) | set(model.config["validation_layout_seeds"])
    if seen & set(seeds) and not allow_seen_seeds:
        raise ValueError(
            "Evaluation layouts overlap training/validation; select held-out seeds or explicitly allow seen seeds"
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    episode_root = output / "episodes"
    episode_root.mkdir()
    size = model.config["model"]["image_shape"][1]
    environment = make_environment(size=size, max_steps=max_steps)
    rows, initial_hashes = [], {}
    try:
        for mode in modes:
            for seed in seeds:
                for color, goal in GOALS.items():
                    observation = environment.reset(seed)
                    environment.configure_episode_goal(goal)
                    model.validate_environment(environment.spec.to_dict())
                    initial = observation_hash(observation)
                    if seed in initial_hashes and initial_hashes[seed] != initial:
                        raise ValueError(
                            "Paired initial observations changed across instructions or control modes"
                        )
                    initial_hashes[seed] = initial
                    actual = (
                        GOALS["red"]
                        if mode == "fixed-red"
                        else GOALS["blue" if color == "red" else "red"]
                        if mode == "swapped"
                        else goal
                    )
                    name = f"{mode}-{seed}-{color}.zip"
                    writer = EpisodeWriter(
                        episode_root,
                        environment.spec,
                        observation,
                        seed=seed,
                        policy={
                            "name": "robopolicy-goalbc",
                            "runtime": {
                                **model.metadata,
                                "effective_instruction": actual,
                                "requested_goal": goal,
                                "control_mode": mode,
                            },
                        },
                    )
                    try:
                        for step in range(max_steps):
                            action = model.predict(
                                rgb=observation.images[model.processor["camera"]],
                                state=observation.state,
                                instruction=actual,
                            )
                            writer.metadata["policy"]["runtime"].update(model.last_diagnostics)
                            result = environment.step(action)
                            writer.append(action, result)
                            observation = result.observation
                            if result.terminated or result.truncated:
                                break
                        writer.save(
                            episode_root / name,
                            end_reason="terminated" if result.terminated else "truncated",
                        )
                    finally:
                        writer.close()
                    episode = Episode(episode_root / name)
                    row = {
                        "mode": mode,
                        "layout_seed": seed,
                        "requested_instruction": goal,
                        "model_instruction": actual,
                        "steps": episode.steps,
                        "success": episode.summary()["success"],
                        "reached_color": environment.env.unwrapped.info()["reached_color"],
                        "episode": "episodes/" + name,
                        "initial_observation_sha256": initial,
                    }
                    rows.append(row)
                print(
                    f"[evaluate] {mode} layout {seed}: "
                    + ", ".join(
                        f"{r['requested_instruction']} {r['success']} ({r['steps']} steps)"
                        for r in rows[-2:]
                    ),
                    flush=True,
                )
                write_json(output / "trials.json", rows)
    finally:
        environment.close()
    metrics = {}
    for mode in modes:
        trials = [r for r in rows if r["mode"] == mode]
        paired = [
            all(r["success"] is True for r in trials if r["layout_seed"] == seed) for seed in seeds
        ]
        metrics[mode] = {
            "trials": len(trials),
            "successes": sum(r["success"] is True for r in trials),
            "success_rate": sum(r["success"] is True for r in trials) / len(trials),
            "paired_layouts": layouts,
            "paired_successes": sum(paired),
            "paired_success_rate": sum(paired) / layouts,
        }
    report = {
        "schema": "robopolicy-evaluation-v1",
        "complete": True,
        "model_sha256": model.metadata["model_sha256"],
        "dataset_sha256": model.config["dataset_sha256"],
        "contract_sha256": model.config["contract_sha256"],
        "seed_start": seed_start,
        "layouts": layouts,
        "step_cap": max_steps,
        "seen_seeds_allowed": allow_seen_seeds,
        "paired_initial_observations_equal": True,
        "metrics": metrics,
        "trials": rows,
        "scope": "Two known instructions on unseen seeded layouts from the same small planar reaching distribution. No grasping, other robots, open-vocabulary language or foundation-model capability is established.",
    }
    write_json(output / "evaluation.json", report)
    print("[evaluate] " + str(metrics), flush=True)
    return report
