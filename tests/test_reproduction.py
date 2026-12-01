import copy

import pytest

from robopolicy.reproduction import PUSHT_REFERENCE, compare_pusht


def test_reproduction_counts_native_success_not_normalized_reward_threshold():
    raw = {
        "per_task": [{"metrics": {"successes": [False, True], "max_rewards": [0.98, 1.0]}}],
        "overall": {"n_success": 1},
    }
    request = {
        "episodes": 2,
        "batch_size": 2,
        "seed": 1000,
        "device": "cpu",
        "model_manifest_sha256": "a" * 64,
        "model_source": {"downloaded_files": {"model.safetensors": "b" * 64}},
    }
    result = compare_pusht(raw, request)
    assert result["metrics"]["success_rate"] == 0.5
    assert result["trials"][0]["success"] is False
    assert result["trials"][1]["seed"] == 1001
    assert not result["protocol"]["published_episode_batch_seed_counts_matched"]
    assert not result["protocol"]["published_math_mode_matched"]
    assert result["evidence_kind"] == "public-checkpoint-reevaluation"
    bad = copy.deepcopy(raw)
    bad["overall"]["n_success"] = 2
    with pytest.raises(ValueError, match="aggregate"):
        compare_pusht(bad, request)
    raw["per_task"][0]["metrics"]["max_rewards"][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        compare_pusht(raw, request)


def test_full_published_seed_batch_protocol_is_identified_but_not_training_reproduction():
    request = {key: PUSHT_REFERENCE[key] for key in ("episodes", "batch_size", "seed")}
    request.update(
        device="cuda",
        tf32=True,
        model_manifest_sha256="a" * 64,
        model_source={"downloaded_files": {"model.safetensors": "b" * 64}},
    )
    raw = {
        "per_task": [
            {"metrics": {"successes": [True] * 327 + [False] * 173, "max_rewards": [1.0] * 500}}
        ],
        "overall": {"n_success": 327},
    }
    result = compare_pusht(raw, request)
    assert result["protocol"]["published_episode_batch_seed_counts_matched"]
    assert result["protocol"]["published_math_mode_matched"]
    assert result["metrics"]["success_rate_difference_from_reference"] == 0
    assert "does not reproduce" in result["limitations"][0]


def test_pusht_default_protocol_survives_libero_extension(monkeypatch, tmp_path):
    import robopolicy.reproduction as reproduction

    monkeypatch.setattr(
        reproduction,
        "verified_pretrained",
        lambda *a, **kw: (tmp_path / "model/data", {"downloaded_files": {}}, "a" * 64),
    )
    plan = reproduction.reproduce_benchmark(
        "diffusion-pusht", "model", tmp_path / "run", dry_run=True
    )
    assert plan["request"]["episodes"] == 500
    assert plan["request"]["batch_size"] == 50
    assert not (tmp_path / "run").exists()
    with pytest.raises(ValueError, match="LIBERO"):
        reproduction.reproduce_benchmark(
            "diffusion-pusht", "model", tmp_path / "run", suite="libero_spatial"
        )
