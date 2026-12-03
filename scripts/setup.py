"""Install into a checkout-local environment; never changes system packages."""

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", choices=["cpu", "cu126", "cu132"], default="cpu")
    parser.add_argument("--sim-source", type=Path, help="Use a local robogogogo checkout")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument(
        "--profile",
        choices=["sim", "lerobot", "robomimic", "pi05", "online", "model-based"],
        default="sim",
    )
    parser.add_argument("--vla", action="store_true", help="Add SmolVLA to the LeRobot profile")
    parser.add_argument(
        "--benchmarks", action="store_true", help="Add public simulator benchmarks to LeRobot"
    )
    parser.add_argument(
        "--libero", action="store_true", help="Add pinned LIBERO evaluation to LeRobot"
    )
    args = parser.parse_args()
    if args.profile in {"online", "model-based"} and (
        sys.platform != "linux" or sys.version_info[:2] != (3, 12)
    ):
        parser.error("The qualified online learning profiles require Linux and Python 3.12")
    if args.profile in {"online", "model-based"} and args.torch != "cpu":
        parser.error("The qualified online SAC setup currently uses --torch cpu")
    if args.profile == "pi05" and args.torch not in {"cpu", "cu132"}:
        parser.error("The PI05 profile uses --torch cpu or cu132")
    if args.profile != "pi05" and args.torch == "cu132":
        parser.error("CUDA 13.2 is qualified only for the PI05 profile")
    if args.libero and sys.platform != "linux":
        parser.error("The LIBERO EGL adapter currently requires Linux")
    if (args.vla or args.benchmarks or args.libero) and args.profile != "lerobot":
        parser.error("--vla, --benchmarks and --libero require --profile lerobot")
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        parser.error("Use Python 3.11, 3.12 or 3.13")
    if args.profile in {"lerobot", "pi05"} and sys.version_info[:2] < (3, 12):
        parser.error("LeRobot 0.7 requires Python 3.12 or 3.13")
    if args.torch in {"cu126", "cu132"} and (
        sys.platform != "linux" or platform.machine() != "x86_64"
    ):
        parser.error("This CUDA installer supports Linux x86_64; use CPU on other platforms")
    root = Path(__file__).resolve().parents[1]
    if args.profile not in {"sim", "online", "model-based"} and args.sim_source:
        parser.error("--sim-source applies to sim, online or model-based profiles")
    environment = root / (".venv" if args.profile == "sim" else ".venv-" + args.profile)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    cache = root / "runs/setup"
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "TMPDIR": str(cache / "tmp"),
        "PIP_CACHE_DIR": str(cache / "pip-cache"),
        "PATH": str(python.parent) + os.pathsep + os.environ.get("PATH", ""),
    }

    def run(*command):
        subprocess.run([str(value) for value in command], env=env, check=True)

    if not python.is_file():
        print("[setup] Creating .venv in this checkout", flush=True)
        run(sys.executable, "-m", "venv", environment)
    # uv-created environments may omit pip. ensurepip only touches this venv.
    run(python, "-m", "ensurepip", "--upgrade")
    print(
        f"[setup] Installing PyTorch ({args.torch}); first setup downloads dependencies", flush=True
    )
    torch_args = []
    if sys.platform != "darwin":
        torch_args = ["--index-url", f"https://download.pytorch.org/whl/{args.torch}"]
    base_torch = (
        "2.13.0"
        if args.profile in {"online", "model-based"}
        else "2.14.1"
        if args.profile == "pi05"
        else "2.7.1"
    )
    torch_version = base_torch if sys.platform == "darwin" else f"{base_torch}+{args.torch}"
    packages = [f"torch=={torch_version}"]
    if args.profile in ("lerobot", "robomimic", "pi05"):
        base_vision = "0.29.1" if args.profile == "pi05" else "0.22.1"
        vision_version = base_vision if sys.platform == "darwin" else f"{base_vision}+{args.torch}"
        packages.append(f"torchvision=={vision_version}")
    run(python, "-m", "pip", "install", *packages, *torch_args)
    package = str(root) + ("[dev]" if args.dev else "")
    if args.profile in {"online", "model-based"}:
        source = (args.sim_source or root.parent / "robogogogo").expanduser().resolve()
        if not (source / "pyproject.toml").is_file():
            parser.error("Online setup needs --sim-source pointing to a RoboGoGoGo 0.23+ checkout")
        run(
            python,
            "-m",
            "pip",
            "install",
            "-e",
            str(source) + ("[model-based]" if args.profile == "model-based" else "[online-rl]"),
        )
        package = (
            str(root) + ("[model-based,dev]" if args.dev else "[model-based]")
            if args.profile == "model-based"
            else str(root) + ("[online,dev]" if args.dev else "[online]")
        )
    elif args.profile == "lerobot":
        extras = ["hub", "lerobot"]
        extras += [name for name in ("vla", "benchmarks", "libero", "dev") if getattr(args, name)]
        package = str(root) + "[" + ",".join(extras) + "]"
    elif args.profile == "pi05":
        package = str(root) + ("[hub,pi05,dev]" if args.dev else "[hub,pi05,packages]")
    elif args.profile == "robomimic":
        run(python, "-m", "pip", "install", "cmake>=3.22,<4")
        package = str(root) + ("[hub,robomimic,dev]" if args.dev else "[hub,robomimic]")
    elif args.sim_source:
        source = args.sim_source.expanduser().resolve()
        if not (source / "pyproject.toml").is_file():
            parser.error("--sim-source must be a robogogogo source checkout")
        run(python, "-m", "pip", "install", "-e", source, "mujoco==3.3.7", "gymnasium>=1.1,<2")
    else:
        package = str(root) + ("[sim,dev]" if args.dev else "[sim]")
    run(python, "-m", "pip", "install", "-e", package)
    run(python, "-m", "robopolicy", "doctor")
    print(f"[setup] Ready: {python}. Run {python} -m robopolicy --help", flush=True)


if __name__ == "__main__":
    main()
