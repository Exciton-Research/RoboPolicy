"""Run upstream trainers in their own Python environment, with auditable provenance."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from importlib.resources import files
from pathlib import Path

from .artifacts import read_json, relative_file, sha256, write_json


def recipes():
    root = files("robopolicy").joinpath("recipes")
    return {
        item.name.removesuffix(".json"): json.loads(item.read_text())
        for item in root.iterdir()
        if item.name.endswith(".json")
    }


def load_recipe(name):
    recipe = read_json(name) if Path(name).is_file() else recipes().get(name)
    if not isinstance(recipe, dict) or recipe.get("schema") != "robopolicy-upstream-recipe-v1":
        raise ValueError("Choose a built-in recipe or a robopolicy-upstream-recipe-v1 JSON file")
    if recipe.get("backend") not in {"lerobot", "robomimic"}:
        raise ValueError("Unsupported upstream training backend")
    return recipe


def verified_source(path):
    path = Path(path).expanduser().resolve()
    manifest = path / "dataset-source.json" if path.is_dir() else path
    source = read_json(manifest)
    if source.get("complete") is not True or source.get("metadata_only") is not False:
        raise ValueError("Training requires a completed data download, not metadata only")
    if source.get("format") not in {"lerobot", "robomimic"} or not source.get("downloaded_files"):
        raise ValueError("Expected a verified native dataset source")
    root = manifest.parent / "data"
    for name, expected in source["downloaded_files"].items():
        if sha256(relative_file(root, name)) != expected:
            raise ValueError(f"Downloaded dataset changed: {name}")
    return root, source, sha256(manifest)


def train_upstream(
    recipe, dataset, output, *, python=None, steps=None, batch_size=None, init_release=None
):
    definition = load_recipe(recipe)
    if any(v is not None and (type(v) is not int or v < 1) for v in (steps, batch_size)):
        raise ValueError("Use positive integer steps and batch size")
    root, source, source_hash = verified_source(dataset)
    if source["format"] != definition["backend"]:
        raise ValueError("Recipe backend and dataset format differ")
    required_repo = definition.get("dataset_repo")
    if required_repo is not None and source["repo_id"] != required_repo:
        raise ValueError(
            f"Recipe expects {required_repo}; make a custom recipe for another dataset"
        )
    initialization = None
    if init_release is not None:
        from .releases import verify_release

        release_root = Path(init_release).expanduser().resolve()
        release = verify_release(release_root)
        metadata = read_json(release_root / "external-checkpoint.json")
        if (release["backend"], metadata["backend_version"]) != (
            definition["backend"],
            definition["backend_version"],
        ):
            raise ValueError("Initialization release backend/version differs from the recipe")
        initialization = {
            "path": str(release_root),
            "model_id": release["model_id"],
            "version": release["version"],
            "release_sha256": sha256(release_root / "release.json"),
            "weights_sha256": release["files"]["model.safetensors"]["sha256"],
            "mode": "fine-tune weights with a new optimizer; not training-state resume",
        }
    output = Path(output).expanduser().absolute()
    output.mkdir(parents=True, exist_ok=False)
    request = {
        "recipe": definition,
        "dataset": str(root),
        "source": source,
        "source_manifest_sha256": source_hash,
        "output": str(output),
        "overrides": {"steps": steps, "batch_size": batch_size},
        "initialization": initialization,
    }
    write_json(output / "request.json", request)
    command = [
        str(Path(python or sys.executable).expanduser().absolute()),
        "-u",
        "-m",
        f"robopolicy.{definition['backend']}_backend",
        "--request",
        str(output / "request.json"),
    ]
    status = {
        "schema": "robopolicy-upstream-run-v1",
        "status": "running",
        "command": command,
        "backend": definition["backend"],
        "source_manifest_sha256": source_hash,
        "initialization": initialization,
    }
    write_json(output / "run.json", status)
    started = time.monotonic()
    process = None
    try:
        with (output / "train.log").open("x") as log:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=os.name != "nt",
            )

            def consume():
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    # Preserve upstream logs rather than deriving progress from loss.
                    print(line, end="", flush=True)

            reader = threading.Thread(target=consume, daemon=True)
            reader.start()
            while True:
                try:
                    code = process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    print(
                        f"[upstream] Running · {time.monotonic() - started:.0f}s · log: {output / 'train.log'}",
                        flush=True,
                    )
            reader.join()
            if code:
                raise RuntimeError(
                    f"Upstream trainer exited {code}; inspect {output / 'train.log'}"
                )
        result = read_json(output / "result.json")
        status.update(status="completed", result=result)
    except BaseException as error:
        if process is not None and process.poll() is None:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
        status.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=str(error),
        )
        raise
    finally:
        status["wall_seconds"] = round(time.monotonic() - started, 2)
        write_json(output / "run.json", status)
    return result


def evaluate_upstream(artifact, output, *, seeds, steps=400, device="cpu", python=None):
    command = [
        str(Path(python or sys.executable).expanduser().absolute()),
        "-u",
        "-m",
        "robopolicy.robomimic_backend",
        "--artifact",
        str(Path(artifact).resolve()),
        "--output",
        str(Path(output).absolute()),
        "--steps",
        str(steps),
        "--device",
        device,
        "--seeds",
        *map(str, seeds),
    ]
    result = subprocess.run(command)
    if result.returncode:
        raise RuntimeError("Native evaluation failed; inspect the upstream output")
    return read_json(Path(output) / "evaluation.json")
