"""Training inputs, terminal states and resume artifacts stay verifiable."""

import importlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from robopolicy.artifacts import read_json, sha256, verify_artifact, write_json
from robopolicy.lerobot_backend import episode_split
from robopolicy.upstream import run_worker, train_upstream, verified_source, verify_training_request


def source(root, *, manifest_name="dataset-source.json"):
    data = root / "data"
    data.mkdir(parents=True)
    (data / "frames.parquet").write_bytes(b"native data inventory fixture")
    write_json(
        root / manifest_name,
        {
            "format": "lerobot",
            "complete": True,
            "metadata_only": False,
            "repo_id": "lerobot/svla_so100_pickplace",
            "revision": "a" * 40,
            "downloaded_files": {"frames.parquet": sha256(data / "frames.parquet")},
        },
    )
    return root / manifest_name


def request(root):
    manifest = source(root / "source")
    return train_upstream(
        "act-so100", manifest, root / "output", steps=2, device="cpu", dry_run=True
    )["request"]


def test_worker_checks_the_actual_code_and_data_with_no_output_side_effects(tmp_path):
    value = request(tmp_path)
    verified = verify_training_request(value)
    assert verified["training_code"]["source_sha256"] == value["training_code"]["source_sha256"]
    assert verified["verified_dataset_files"] == 1
    assert verified["runtime_versions"]["torch"]
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("change", ["recipe", "manifest", "data", "code"])
def test_worker_rejects_changes_after_launch_preflight(tmp_path, monkeypatch, change):
    import robopolicy.upstream as upstream

    value = request(tmp_path)
    if change == "recipe":
        value["recipe"]["config"]["steps"] += 1
    elif change == "manifest":
        manifest = read_json(value["source_manifest"])
        manifest["license"] = "changed after launch"
        write_json(value["source_manifest"], manifest)
    elif change == "data":
        (Path(value["dataset"]) / "frames.parquet").write_bytes(b"changed after launch")
    else:
        actual = {**value["training_code"], "source_sha256": "0" * 64}
        monkeypatch.setattr(upstream, "code_identity", lambda: actual)
    with pytest.raises(ValueError, match="changed|different RoboPolicy code"):
        verify_training_request(value)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("backend", ["lerobot_backend", "robomimic_backend"])
def test_both_native_workers_verify_inputs_before_importing_their_framework(tmp_path, backend):
    value = request(tmp_path)
    (Path(value["dataset"]) / "frames.parquet").write_bytes(b"changed")
    worker = importlib.import_module("robopolicy." + backend)
    with pytest.raises(ValueError, match="dataset changed"):
        worker.run(value)
    assert not (tmp_path / "output").exists()


def test_custom_manifest_location_and_legacy_request_location_remain_supported(tmp_path):
    manifest = source(tmp_path / "custom", manifest_name="my-source.json")
    value = train_upstream("act-so100", manifest, tmp_path / "output", dry_run=True)["request"]
    assert value["source_manifest"] == str(manifest.resolve())
    verify_training_request(value)
    regular = request(tmp_path / "regular")
    del regular["source_manifest"]
    verify_training_request(regular)


def test_unlisted_data_cannot_enter_native_training_but_hub_cache_is_allowed(tmp_path):
    manifest = source(tmp_path)
    cache = tmp_path / "data/.cache/huggingface"
    cache.mkdir(parents=True)
    (cache / "download.lock").touch()
    verified_source(manifest)
    (tmp_path / "data/extra.parquet").write_bytes(b"not in the source inventory")
    with pytest.raises(ValueError, match="Unlisted dataset file"):
        verified_source(manifest)


def test_robomimic_selected_file_must_be_in_the_verified_inventory(tmp_path):
    manifest = source(tmp_path)
    value = read_json(manifest)
    value.update(format="robomimic", filename="unverified.hdf5")
    (tmp_path / "data/unverified.hdf5").write_bytes(b"not verified")
    write_json(manifest, value)
    with pytest.raises(ValueError, match="filename must be in"):
        verified_source(manifest)


def test_dataset_directory_aliases_cannot_hide_uninventoried_inputs(tmp_path):
    manifest = source(tmp_path)
    (tmp_path / "data/alias").symlink_to(tmp_path / "data", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked"):
        verified_source(manifest)


@pytest.mark.parametrize("indices", [[0, 1, 1, 2], [0, True, 2], [0, -1, 2], [0, 1.0, 2]])
def test_duplicate_or_noninteger_episode_metadata_cannot_change_the_split(indices):
    with pytest.raises(ValueError, match="distinct nonnegative integer"):
        episode_split([{"episode_index": i, "tasks": ["reach"]} for i in indices], None, 0.2)


@pytest.mark.parametrize("result", [{"status": "failed"}, {"status": "running"}, {}, []])
def test_worker_exit_zero_does_not_make_an_incomplete_result_successful(tmp_path, result):
    command = [
        sys.executable,
        "-c",
        "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])",
        str(tmp_path / "result.json"),
        json.dumps(result),
    ]
    with pytest.raises(RuntimeError, match="did not report a completed result"):
        run_worker(tmp_path, command, {"status": "running"})
    assert read_json(tmp_path / "run.json")["status"] == "failed"
    assert read_json(tmp_path / "result.json") == result
    assert (tmp_path / "train.log").exists()


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_failed_reference_training_retains_a_resumable_checkpoint(
    dataset, tmp_path, monkeypatch, failure
):
    import torch
    from safetensors.torch import load_file

    from robopolicy.model import GoalBC
    from robopolicy.train import train

    original = GoalBC.forward
    batches = 0

    def fail_third_batch(self, *args, **kwargs):
        nonlocal batches
        if self.training:
            batches += 1
            if batches == 3:
                raise failure("injected training failure")
        return original(self, *args, **kwargs)

    output = tmp_path / "failed"
    with monkeypatch.context() as patch:
        patch.setattr(GoalBC, "forward", fail_third_batch)
        with pytest.raises(failure, match="injected"):
            train(dataset, output, steps=5, batch_size=8, device="cpu", checkpoint_every=1)
    state = read_json(output / "run.json")
    assert state["status"] == ("interrupted" if failure is KeyboardInterrupt else "failed")
    assert state["completed_steps"] == 2
    assert state["checkpoint"] == "checkpoints/step-0000002"
    assert read_json(output / "checkpoints/latest.json")["step"] == 2
    retained = output / state["checkpoint"]
    verify_artifact(retained)
    assert not (output / "result.json").exists()
    resumed = train(
        dataset, tmp_path / "resumed", steps=5, batch_size=8, device="cpu", resume=retained
    )
    full = train(dataset, tmp_path / "full", steps=5, batch_size=8, device="cpu")
    left, right = [load_file(str(p / "model.safetensors")) for p in (resumed, full)]
    for name in left:
        torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)


@pytest.mark.parametrize("removed", ["trainer.json", "optimizer.safetensors"])
def test_resume_cannot_read_uninventoried_training_state(dataset, checkpoint, tmp_path, removed):
    from robopolicy.train import train

    copied = tmp_path / "copied"
    shutil.copytree(checkpoint, copied)
    manifest = read_json(copied / "artifact.json")
    del manifest["files"][removed]
    write_json(copied / "artifact.json", manifest)
    with pytest.raises(ValueError, match="inventoried trainer and optimizer"):
        train(dataset, tmp_path / "output", steps=8, batch_size=8, device="cpu", resume=copied)
    assert not (tmp_path / "output").exists()


def test_invalid_resume_configuration_does_not_reserve_the_output(dataset, checkpoint, tmp_path):
    from robopolicy.train import train

    with pytest.raises(ValueError, match="Resume requires the same"):
        train(
            dataset,
            tmp_path / "output",
            steps=8,
            batch_size=8,
            seed=5,
            device="cpu",
            resume=checkpoint,
        )
    assert not (tmp_path / "output").exists()


def _native_inputs(tmp_path):
    import os

    checkout = Path(__file__).resolve().parents[1]
    data = Path(os.environ.get("ROBOPOLICY_LIFT_SOURCE", checkout / "runs/public-data/lift-ph"))
    python = Path(
        os.environ.get("ROBOPOLICY_ROBOMIMIC_PYTHON", checkout / ".venv-robomimic/bin/python")
    )
    if not (data / "dataset-source.json").is_file() or not python.is_file():
        pytest.skip("Requires verified Lift data and the native robomimic environment")
    copied = tmp_path / "copied-source"
    shutil.copytree(data, copied, ignore=shutil.ignore_patterns(".cache"))
    return data, copied, python


def _native_enabled():
    import os

    return os.environ.get("ROBOPOLICY_NATIVE_TRAINING") == "1"


@pytest.mark.skipif(not _native_enabled(), reason="Opt-in native robomimic training")
def test_native_training_records_worker_verification_in_the_checkpoint(tmp_path):
    _, copied, python = _native_inputs(tmp_path)
    output = tmp_path / "native-run"
    result = train_upstream(
        "bc-mlp-lift", copied, output, python=python, steps=2, batch_size=2, seed=7, device="cpu"
    )
    assert result["status"] == "completed"
    artifact = read_json(output / "external-checkpoint.json")
    verification = artifact["training_verification"]
    assert verification["source_manifest_sha256"] == sha256(copied / "dataset-source.json")
    assert verification["training_code"] == artifact["training_code"]
    assert verification["verified_dataset_files"] == 1
    assert verification["runtime_versions"]["torch"]
    assert read_json(output / "run.json")["status"] == "completed"


@pytest.mark.skipif(not _native_enabled(), reason="Opt-in native post-training mutation check")
def test_native_training_cannot_publish_after_its_data_changes(tmp_path):
    original, copied, python = _native_inputs(tmp_path)
    output = tmp_path / "native-failure"
    value = train_upstream(
        "bc-mlp-lift",
        copied,
        output,
        python=python,
        steps=2,
        batch_size=2,
        seed=7,
        device="cpu",
        dry_run=True,
    )["request"]
    source_hash = sha256(original / "dataset-source.json")
    data_file = read_json(original / "dataset-source.json")["filename"]
    original_data_hash = sha256(original / "data" / data_file)
    output.mkdir()
    write_json(output / "request.json", value)
    wrapper = tmp_path / "mutate_after_native_train.py"
    wrapper.write_text(
        "import json,sys\n"
        "from pathlib import Path\n"
        "import robomimic.scripts.train as native\n"
        "original = native.train\n"
        "request = json.loads(Path(sys.argv[1]).read_text())\n"
        "def mutate(*args, **kwargs):\n"
        " result = original(*args, **kwargs)\n"
        " file = Path(request['dataset']) / request['source']['filename']\n"
        " with file.open('ab') as stream: stream.write(b'injected-data-change')\n"
        " return result\n"
        "native.train = mutate\n"
        "from robopolicy.robomimic_backend import run\n"
        "run(request)\n"
    )
    with pytest.raises(RuntimeError, match="exited"):
        run_worker(
            output, [str(python), str(wrapper), str(output / "request.json")], {"status": "running"}
        )
    assert read_json(output / "run.json")["status"] == "failed"
    assert "dataset changed" in (output / "train.log").read_text()
    assert not (output / "external-checkpoint.json").exists()
    assert not (output / "result.json").exists()
    assert list((output / "native-output").rglob("*.pth"))
    assert sha256(original / "dataset-source.json") == source_hash
    assert sha256(original / "data" / data_file) == original_data_hash


def test_nonfinite_gradients_cannot_reach_a_reference_checkpoint(dataset, tmp_path, monkeypatch):
    import torch

    from robopolicy.model import GoalBC
    from robopolicy.train import train

    original = GoalBC.forward

    def infinite_gradient(self, *args, **kwargs):
        prediction = original(self, *args, **kwargs)
        if self.training:
            prediction.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
        return prediction

    monkeypatch.setattr(GoalBC, "forward", infinite_gradient)
    output = tmp_path / "nonfinite"
    with pytest.raises(RuntimeError, match="non-finite"):
        train(dataset, output, steps=2, batch_size=8, device="cpu", checkpoint_every=1)
    state = read_json(output / "run.json")
    assert state["status"] == "failed" and state["completed_steps"] == 0
    assert state["checkpoint"] is None
    assert not (output / "checkpoints").exists()
