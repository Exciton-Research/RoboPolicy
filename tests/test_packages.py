import builtins
import json
import subprocess
import sys
import zipfile

import pytest

from robopolicy.__main__ import main
from robopolicy.artifacts import read_json, sha256, write_json
from robopolicy.packages import release_package
from robopolicy.releases import prepare_release, verify_release


@pytest.fixture
def package_release(release_source, tmp_path):
    pytest.importorskip("robogogogo_sdk.builders")
    root, evidence = release_source
    versions = {"robomimic": "0.5.0", "robosuite": "1.5.1", "mujoco": "3.3.7"}
    definition = read_json(root / "environment.json")
    definition["runtime_versions"] = versions
    write_json(root / "environment.json", definition)
    metadata = read_json(root / "external-checkpoint.json")
    metadata["environment_sha256"] = sha256(root / "environment.json")
    write_json(root / "external-checkpoint.json", metadata)
    report = read_json(evidence)
    report["runtime_versions"] = versions
    write_json(evidence, report)
    output = tmp_path / "release"
    prepare_release(
        root,
        output,
        evidence=evidence,
        model_id="test-model",
        version="0.1.0",
        license="apache-2.0",
    )
    return output


def test_cli_exports_release_package_without_loading_training_or_simulation(
    package_release, tmp_path
):
    from robogogogo_sdk import verify_package

    output = tmp_path / "package"
    script = """
import sys
from robopolicy.__main__ import main
assert main(sys.argv[1:]) == 0
assert not {'robogogogo', 'torch', 'mujoco', 'gymnasium', 'fastapi', 'jax'} & sys.modules.keys()
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "release",
            "package",
            "--release",
            str(package_release),
            "--output",
            str(output),
            "--id",
            "example/lift",
            "--evaluation",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = verify_package(output)
    assert json.loads(result.stdout) == manifest
    graph = read_json(output / "entry.json")
    assert graph["nodes"][3]["parameters"] == {"steps": 400, "seeds": [0, 1]}
    assert graph["nodes"][2]["parameters"]["checkpoint"] == "package://self/release"
    assert verify_release(output / "release") == verify_release(package_release)


def test_failed_cli_export_preserves_immutable_release(package_release, tmp_path, capsys):
    expected = sha256(package_release / "release.json")
    assert (
        main(
            [
                "release",
                "package",
                "--release",
                str(package_release),
                "--output",
                str(tmp_path / "invalid"),
                "--id",
                "invalid",
            ]
        )
        == 1
    )
    assert "manifest" in capsys.readouterr().err
    assert not (tmp_path / "invalid").exists()
    assert not list(tmp_path.glob(".package-*"))
    assert sha256(package_release / "release.json") == expected
    verify_release(package_release)


def test_missing_sdk_explains_optional_extra(monkeypatch):
    original = builtins.__import__

    def without_sdk(name, *args, **kwargs):
        if name.startswith("robogogogo_sdk"):
            raise ImportError("Synthetic missing optional dependency")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sdk)
    with pytest.raises(ImportError, match="'packages' extra"):
        release_package("unused", "unused", identity="example/test")


@pytest.mark.parametrize("kind", ["workflow", "environment", "policy"])
def test_direct_archive_uses_shared_contract_and_preserves_source(package_release, tmp_path, kind):
    from jsonschema import Draft202012Validator
    from robogogogo_sdk import entry_schema

    output = tmp_path / f"{kind}.zip"
    expected = sha256(package_release / "release.json")
    assert (
        main(
            [
                "release",
                "package",
                "--release",
                str(package_release),
                "--output",
                str(output),
                "--id",
                "example/model",
                "--kind",
                kind,
                "--archive",
            ]
        )
        == 0
    )
    with zipfile.ZipFile(output) as archive:
        manifest = json.loads(archive.read("package.json"))
        assert set(archive.namelist()) == {"package.json", *manifest["files"]}
        entry = json.loads(archive.read(manifest["entry"]))
        Draft202012Validator(entry_schema(kind)).validate(entry)
        assert json.loads(archive.read("release/release.json")) == verify_release(package_release)
    assert sha256(package_release / "release.json") == expected
    assert not list(tmp_path.glob(".package-*"))
    original = output.read_bytes()
    with pytest.raises(ValueError, match="new package output"):
        release_package(package_release, output, identity="example/model", archive=True)
    assert output.read_bytes() == original


def test_format_command_matches_shared_catalog(capsys):
    from robogogogo_sdk import data_formats

    assert main(["formats"]) == 0
    assert json.loads(capsys.readouterr().out) == data_formats()
