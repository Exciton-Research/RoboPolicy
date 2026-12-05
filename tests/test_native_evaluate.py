import pytest

from robopolicy.artifacts import canonical_contract, contract_hash, read_json
from robopolicy.benchmark import GOALS
from robopolicy.bridge import export_workflow
from robopolicy.native_evaluate import dataset_binding, evaluate_native
from robopolicy.policy import Policy


def test_generated_dataset_binding_requires_identity_and_explicit_goal(dataset, checkpoint):
    model = Policy(checkpoint)
    with pytest.raises(ValueError, match="multiple instructions"):
        dataset_binding(dataset, model)
    config = dataset_binding(dataset, model, instruction=GOALS["blue"], max_steps=5)
    assert config.kwargs["target_color"] == "blue" and config.max_steps == 5
    with pytest.raises(ValueError, match="outside"):
        dataset_binding(dataset, model, instruction="Pick a cup")
    model.config["dataset_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="exact dataset"):
        dataset_binding(dataset, model, instruction=GOALS["red"])


def test_native_evaluation_preserves_fresh_recordings_and_workflow(dataset, checkpoint, tmp_path):
    report = evaluate_native(
        checkpoint,
        dataset,
        tmp_path / "evaluation",
        layouts=1,
        seed_start=500000,
        max_steps=5,
        instruction=GOALS["red"],
    )
    assert report["complete"] and report["errors"] == 0
    assert report["trials"][0]["steps"] == 5
    assert (tmp_path / "evaluation/report.html").is_file()
    assert read_json(tmp_path / "evaluation/summary.json")["episodes"] == report["trials"]
    with pytest.raises(ValueError, match="overlap"):
        evaluate_native(
            checkpoint,
            dataset,
            tmp_path / "seen",
            layouts=1,
            seed_start=0,
            instruction=GOALS["red"],
        )
    assert not (tmp_path / "seen").exists()
    graph = export_workflow(
        checkpoint,
        tmp_path / "workflow.json",
        dataset=dataset,
        instruction=GOALS["blue"],
        max_steps=10,
    )
    task = next(n["parameters"]["config"] for n in graph["nodes"] if n["type"] == "task")
    assert task["kwargs"]["target_color"] == "blue" and task["max_steps"] == 10
    with pytest.raises(FileExistsError):
        export_workflow(
            checkpoint, tmp_path / "workflow.json", dataset=dataset, instruction=GOALS["blue"]
        )


def test_shared_contract_does_not_change_existing_fingerprints(dataset):
    manifest = read_json(dataset / "dataset.json")
    from robogogogo.workbench.episodes import Episode

    episode = Episode(dataset / manifest["episodes"][0]["path"])
    assert contract_hash(canonical_contract(episode.spec.to_dict())) == manifest["contract_sha256"]


def test_native_evaluation_retains_partial_failures_and_continues(
    dataset, checkpoint, tmp_path, monkeypatch
):
    original, calls = Policy.predict, [0]

    def fail_second(self, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("Injected inference interruption")
        return original(self, **kwargs)

    monkeypatch.setattr(Policy, "predict", fail_second)
    report = evaluate_native(
        checkpoint,
        dataset,
        tmp_path / "failed",
        layouts=2,
        seed_start=500010,
        max_steps=3,
        instruction=GOALS["red"],
    )
    assert report["complete"] and report["errors"] == 1
    assert report["trials"][0]["steps"] == 1 and report["trials"][0]["episode"]
    assert "Injected" in report["trials"][0]["error"]
    assert report["trials"][1]["steps"] == 3 and report["trials"][1]["error"] is None
