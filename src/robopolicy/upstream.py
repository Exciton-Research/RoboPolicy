"""Run upstream trainers in their own Python environment, with auditable provenance."""

import json
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
from importlib import metadata
from importlib.resources import files
from pathlib import Path

from .artifacts import read_json, relative_file, sha256, write_json
from .pretrained import verified_pretrained
from .training import code_identity, describe_recipe, recipe_identity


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
    config = recipe.get("config")
    if not isinstance(config, dict) or any(
        not isinstance(recipe.get(key), str) or not recipe[key].strip()
        for key in ("name", "backend_version", "scope")
    ):
        raise ValueError("Recipe needs name, backend_version, scope and native config")
    if recipe["backend"] == "lerobot":
        if not isinstance(config.get("policy"), dict) or not isinstance(
            config["policy"].get("type"), str
        ):
            raise ValueError("LeRobot recipe needs a native policy type")
        dataset = config.get("dataset")
        fraction = dataset.get("eval_split") if isinstance(dataset, dict) else None
        if type(fraction) not in (float, int) or not 0 < fraction < 1:
            raise ValueError(
                "LeRobot recipe needs a held-out episode fraction between zero and one"
            )
        steps = config.get("steps")
    else:
        if not isinstance(config.get("algo_name"), str) or not isinstance(
            config.get("train"), dict
        ):
            raise ValueError("robomimic recipe needs a native algorithm and train config")
        steps = recipe.get("steps")
    if type(steps) is not int or steps < 1:
        raise ValueError("Recipe needs a positive native training step count")
    return recipe


def _source_manifest(path):
    path = Path(path).expanduser().resolve()
    return path / "dataset-source.json" if path.is_dir() else path


def verified_source(path):
    manifest = _source_manifest(path)
    source = read_json(manifest)
    if (
        not isinstance(source, dict)
        or source.get("complete") is not True
        or source.get("metadata_only") is not False
    ):
        raise ValueError("Training requires a completed data download, not metadata only")
    inventory = source.get("downloaded_files")
    if (
        source.get("format") not in {"lerobot", "robomimic"}
        or not isinstance(inventory, dict)
        or not inventory
    ):
        raise ValueError("Expected a verified native dataset source with a file inventory")
    if source["format"] == "robomimic" and (
        not isinstance(source.get("filename"), str) or source["filename"] not in inventory
    ):
        raise ValueError("The native robomimic filename must be in the verified dataset inventory")
    root = manifest.parent / "data"
    for name, expected in inventory.items():
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Dataset inventory requires SHA256 file hashes")
        if sha256(relative_file(root, name)) != expected:
            raise ValueError(f"Downloaded dataset changed: {name}")
    for file in root.rglob("*"):
        name = file.relative_to(root)
        if ".cache" in name.parts:
            continue
        relative_file(root, name.as_posix())
        if file.is_symlink() and file.is_dir():
            raise ValueError(f"Dataset subdirectories cannot be symlinked: {name}")
        if file.is_file() and name.as_posix() not in inventory:
            raise ValueError(f"Unlisted dataset file: {name}; keep the verified source immutable")
    return root, source, sha256(manifest)


def verify_training_request(request):
    """Check the actual worker and data before training and before publishing weights."""
    recipe = request["recipe"]
    if recipe_identity(recipe) != request.get("recipe_sha256"):
        raise ValueError("Training recipe changed since the request was created")
    actual_code = code_identity()
    requested_code = request.get("training_code") or {}
    if any(
        actual_code[key] != requested_code.get(key) for key in ("source_sha256", "package_version")
    ):
        raise ValueError(
            "Selected worker has different RoboPolicy code from the training request; update the selected installation or create a fresh request"
        )
    manifest = (
        request.get("source_manifest") or Path(request["dataset"]).parent / "dataset-source.json"
    )
    root, source, digest = verified_source(manifest)
    if (
        root.resolve() != Path(request["dataset"]).resolve()
        or source != request["source"]
        or digest != request["source_manifest_sha256"]
    ):
        raise ValueError("Dataset source changed since the training request was created")
    initialization = {}
    for name, assets_only in (("pretrained", False), ("model_assets", True)):
        reference = request.get(name)
        if reference:
            _, actual, manifest_hash = verified_pretrained(
                reference["path"], assets_only=assets_only, expected=recipe.get(name)
            )
            if (
                actual != reference["source"]
                or manifest_hash != reference["source_manifest_sha256"]
            ):
                raise ValueError("Pretrained model or assets changed since the training request")
            initialization[name + "_manifest_sha256"] = manifest_hash
    if request.get("initialization"):
        from .finetune import parent_release

        parent_release(request)
        initialization["parent_release_sha256"] = request["initialization"]["release_sha256"]
    return {
        **initialization,
        "recipe_sha256": request["recipe_sha256"],
        "source_manifest_sha256": digest,
        "verified_dataset_files": len(source["downloaded_files"]),
        "training_code": actual_code,
        "runtime_versions": {
            "python": platform.python_version(),
            "torch": metadata.version("torch"),
            "numpy": metadata.version("numpy"),
        },
    }


def train_upstream(
    recipe,
    dataset,
    output,
    *,
    python=None,
    steps=None,
    batch_size=None,
    init_release=None,
    seed=None,
    device=None,
    dry_run=False,
    pretrained=None,
    model_assets=None,
):
    definition = load_recipe(recipe)
    if any(v is not None and (type(v) is not int or v < 1) for v in (steps, batch_size)):
        raise ValueError("Use positive integer steps and batch size")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("Use an integer training seed between 0 and 2^32-1")
    if device is not None and device not in {"cpu", "cuda", "auto"}:
        raise ValueError("Choose auto, cpu or cuda for training")
    root, source, source_hash = verified_source(dataset)
    if source["format"] != definition["backend"]:
        raise ValueError("Recipe backend and dataset format differ")
    required_repo = definition.get("dataset_repo")
    if required_repo is not None and source["repo_id"] != required_repo:
        raise ValueError(
            f"Recipe expects {required_repo}; make a custom recipe for another dataset"
        )
    if (
        definition.get("dataset_revision") is not None
        and source["revision"] != definition["dataset_revision"]
    ):
        raise ValueError("Dataset revision differs from the recipe pin")
    initialization = None
    public_model = assets = None
    if pretrained is not None:
        if init_release is not None or definition["backend"] != "lerobot":
            raise ValueError(
                "Public pretrained initialization requires LeRobot and no --init-release"
            )
        data, report, digest = verified_pretrained(
            pretrained, expected=definition.get("pretrained")
        )
        if read_json(data / "config.json").get("type") != definition["config"]["policy"]["type"]:
            raise ValueError("Public pretrained policy architecture differs from the recipe")
        public_model = {
            "path": str(data.parent),
            "source": report,
            "source_manifest_sha256": digest,
        }
    elif definition.get("pretrained") and init_release is None:
        raise ValueError("This recipe requires a verified --pretrained public model download")
    if model_assets is not None:
        if definition["backend"] != "lerobot":
            raise ValueError("Model assets require the LeRobot backend")
        data, report, digest = verified_pretrained(
            model_assets, assets_only=True, expected=definition.get("model_assets")
        )
        assets = {"path": str(data.parent), "source": report, "source_manifest_sha256": digest}
    elif definition.get("model_assets") and init_release is None:
        raise ValueError(
            "This recipe requires verified --model-assets for its tokenizer and VLM config"
        )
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
    if output.exists():
        raise ValueError("Training outputs are immutable; choose a fresh output directory")
    request = {
        "recipe": definition,
        "dataset": str(root),
        "source": source,
        "source_manifest_sha256": source_hash,
        "source_manifest": str(_source_manifest(dataset)),
        "output": str(output),
        "overrides": {"steps": steps, "batch_size": batch_size, "seed": seed, "device": device},
        "initialization": initialization,
        "pretrained": public_model,
        "model_assets": assets,
        "recipe_sha256": recipe_identity(definition),
        "training_code": code_identity(),
        "policy": describe_recipe(definition),
    }
    command = [
        str(Path(python or sys.executable).expanduser().absolute()),
        "-u",
        "-m",
        f"robopolicy.{definition['backend']}_backend",
        "--request",
        str(output / "request.json"),
    ]
    if dry_run:
        return {
            "schema": "robopolicy-training-plan-v1",
            "dry_run": True,
            "request": request,
            "command": command,
            "scope": "Recipe/data/provenance preflight only; native runtime and execution checks occur in the selected backend.",
        }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "request.json", request)
    status = {
        "schema": "robopolicy-upstream-run-v1",
        "status": "running",
        "command": command,
        "backend": definition["backend"],
        "source_manifest_sha256": source_hash,
        "initialization": initialization,
        "recipe_sha256": request["recipe_sha256"],
        "training_code": request["training_code"],
        "policy": request["policy"],
    }
    return run_worker(output, command, status)


def run_worker(output, command, status, *, log_name="train.log"):
    """Supervise a native worker with durable status, logs and process-group cancellation."""
    write_json(output / "run.json", status)
    started = time.monotonic()
    process = None
    forwarding_failed = threading.Event()
    reader_errors = []

    def emit(message, *, end="\n"):
        # A full external stdout destination must not stop draining the worker pipe.
        # The workspace log remains the durable source even if live forwarding fails.
        if not forwarding_failed.is_set():
            try:
                print(message, end=end, flush=True)
            except OSError:
                forwarding_failed.set()

    try:
        with (output / log_name).open("x") as log:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=os.name != "nt",
            )

            def consume():
                try:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        emit(line, end="")
                except Exception as error:
                    reader_errors.append(error)

            reader = threading.Thread(target=consume, daemon=True)
            reader.start()
            while True:
                try:
                    code = process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    if reader_errors:
                        raise RuntimeError(f"Unable to write native log: {reader_errors[0]}")
                    emit(
                        f"[upstream] Running · {time.monotonic() - started:.0f}s · log: {output / log_name}",
                    )
            reader.join()
            if reader_errors:
                raise RuntimeError(f"Unable to write native log: {reader_errors[0]}")
            if code:
                raise RuntimeError(f"Upstream worker exited {code}; inspect {output / log_name}")
        result = read_json(output / "result.json")
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise RuntimeError(
                "Native worker did not report a completed result; inspect result.json and the run log"
            )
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
        if forwarding_failed.is_set():
            status["live_output_forwarding_failed"] = True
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
