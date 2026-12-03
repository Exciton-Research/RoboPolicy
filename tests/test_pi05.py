"""PI05 requires strict native weights, portable tokenizer assets and explicit LIBERO semantics."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from robopolicy.artifacts import read_json, sha256, write_json
from robopolicy.pi05 import load_pi05_checkpoint
from robopolicy.releases import prepare_release, release_workflow, verify_release


def test_pi05_loading_never_returns_random_weights_after_a_checkpoint_error(tmp_path):
    class Policy(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.layer = torch.nn.Linear(2, 1)

        def _convert_openpi_state_dict(self, values):
            return {key.removeprefix("native."): value for key, value in values.items()}

    save_file(
        {
            "native.layer.weight": torch.tensor([[2.0, 3.0]]),
            "native.layer.bias": torch.tensor([4.0]),
        },
        tmp_path / "model.safetensors",
    )
    model = load_pi05_checkpoint(Policy, SimpleNamespace(), tmp_path, "cpu")
    assert not model.training
    torch.testing.assert_close(model.layer(torch.tensor([[1.0, 1.0]])), torch.tensor([[9.0]]))
    save_file({"native.layer.weight": torch.ones(1, 2)}, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_pi05_checkpoint(Policy, SimpleNamespace(), tmp_path, "cpu")
    (tmp_path / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        load_pi05_checkpoint(
            lambda cfg: pytest.fail("Missing weights must not allocate a policy"),
            None,
            tmp_path,
            "cpu",
        )


@pytest.fixture
def pi05_artifact(tmp_path):
    from robogogogo_sdk.libero_profiles import DATASET, PROFILE, definition

    root = tmp_path / "training"
    checkpoint = root / "native/pretrained_model"
    checkpoint.mkdir(parents=True)
    config = {
        "type": "pi05",
        "device": "cuda",
        "n_action_steps": 10,
        "text_tokenizer_name": str(root / "model-assets"),
        "normalization_mapping": {"STATE": "MEAN_STD", "ACTION": "MEAN_STD", "VISUAL": "IDENTITY"},
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [8]},
            "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
            "observation.images.image2": {"type": "VISUAL", "shape": [3, 256, 256]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [7]}},
    }
    source = {
        **DATASET,
        "license": "apache-2.0",
        "robot_type": "panda",
        "fps": 10.0,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [8]},
            "action": {"dtype": "float32", "shape": [7]},
            "observation.images.image": {"dtype": "video", "shape": [256, 256, 3]},
            "observation.images.image2": {"dtype": "video", "shape": [256, 256, 3]},
        },
    }
    write_json(checkpoint / "config.json", config)
    write_json(
        checkpoint / "train_config.json",
        {"steps": 200, "policy": config, "dataset": {"root": str(root / "data")}},
    )
    write_json(
        checkpoint / "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "tokenizer_processor",
                    "config": {"tokenizer_name": str(root / "model-assets")},
                }
            ]
        },
    )
    write_json(checkpoint / "policy_postprocessor.json", {"steps": []})
    save_file({"native.weight": torch.ones(2)}, checkpoint / "model.safetensors")
    assets = root / "model-assets"
    assets.mkdir()
    write_json(assets / "config.json", {"type": "pi05-tokenizer"})
    write_json(assets / "tokenizer.json", {"fixture": True})
    (assets / "GEMMA_TERMS.txt").write_text("Gemma terms fixture")
    (assets / "GEMMA_PROHIBITED_USE.txt").write_text("Gemma restrictions fixture")
    write_json(root / "environment.json", definition(source, config))
    metadata = {
        "schema": "robopolicy-external-checkpoint-v1",
        "format": "lerobot-pretrained",
        "backend": "lerobot",
        "backend_version": "0.7.0",
        "checkpoint": "native/pretrained_model",
        "policy_type": "pi05",
        "language_conditioned": True,
        "dataset": source,
        "pretrained_source": {
            "repo_id": "lerobot/pi05-libero",
            "revision": "9ba5431256f4136a01c224ab0307b0d3035cc92c",
            "license": "gemma",
        },
        "training_seed": 0,
        "model_assets": {
            "path": "model-assets",
            "source": {"downloaded_files": {p.name: sha256(p) for p in assets.iterdir()}},
        },
        "environment": "environment.json",
        "environment_sha256": sha256(root / "environment.json"),
        "simulation": {"adapter": "lerobot-libero", "profile": PROFILE},
        "files": {p.name: sha256(p) for p in checkpoint.iterdir()},
    }
    write_json(root / "external-checkpoint.json", metadata)
    evidence = tmp_path / "offline.json"
    write_json(
        evidence,
        {
            "schema": "robopolicy-public-data-validation-v1",
            "dataset": DATASET["repo_id"],
            "revision": DATASET["revision"],
            "steps": 200,
            "model_sha256": sha256(checkpoint / "model.safetensors"),
            "train_episodes": [0],
            "validation_episodes": [1],
            "validation": [{"step": 200, "native_eval_loss": 0.4}],
        },
    )
    return root, evidence


def test_pi05_release_retains_terms_binding_and_movable_tokenizer(pi05_artifact, tmp_path):
    source, evidence = pi05_artifact
    output = tmp_path / "release"
    original = sha256(source / "external-checkpoint.json")
    result = prepare_release(
        source, output, evidence=evidence, model_id="pi05-lab", version="0.1.0", license="gemma"
    )
    assert result["workbench_status"] == "supported"
    assert read_json(output / "workbench.json")["adapter"] == "lerobot-libero"
    assert read_json(output / "config.json")["text_tokenizer_name"] == "assets/tokenizer"
    step = read_json(output / "policy_preprocessor.json")["steps"][0]
    assert step["config"]["tokenizer_name"] == "assets/tokenizer"
    assert (output / "LICENSE").read_text() == "Gemma terms fixture"
    assert "Gemma is provided under" in (output / "NOTICE.txt").read_text()
    assert sha256(source / "external-checkpoint.json") == original
    moved = tmp_path / "moved"
    output.rename(moved)
    assert verify_release(moved) == result
    graph = release_workflow(moved, tmp_path / "workflow.json")
    assert (
        next(n["parameters"]["config"]["backend"] for n in graph["nodes"] if n["type"] == "task")
        == "libero"
    )
    assert next(
        n["parameters"]["checkpoint"] for n in graph["nodes"] if n["type"] == "policy"
    ) == str(moved)
    with pytest.raises(ValueError, match="offline evidence"):
        release_workflow(moved, tmp_path / "fake-evaluation.json", evaluation=True)
    assert not (tmp_path / "fake-evaluation.json").exists()


def test_pi05_release_cannot_silently_relicense_pretrained_weights(pi05_artifact, tmp_path):
    source, evidence = pi05_artifact
    with pytest.raises(ValueError, match="preserve them"):
        prepare_release(
            source,
            tmp_path / "bad",
            evidence=evidence,
            model_id="pi05",
            version="0.1.0",
            license="apache-2.0",
        )
    assert not (tmp_path / "bad").exists()


def test_pi05_release_rejects_stale_simulator_contract_and_keeps_run(pi05_artifact, tmp_path):
    source, evidence = pi05_artifact
    value = read_json(source / "environment.json")
    value["task_config"]["camera_size"] = [128, 128]
    write_json(source / "environment.json", value)
    metadata = read_json(source / "external-checkpoint.json")
    metadata["environment_sha256"] = sha256(source / "environment.json")
    write_json(source / "external-checkpoint.json", metadata)
    with pytest.raises(ValueError, match="binding differs"):
        prepare_release(
            source,
            tmp_path / "bad",
            evidence=evidence,
            model_id="pi05",
            version="0.1.0",
            license="gemma",
        )
    assert not (tmp_path / "bad").exists()
    assert (source / "native/pretrained_model/model.safetensors").is_file()
