"""Pinned PI05 loading and native-trainer compatibility; no replacement algorithm."""

import argparse
import importlib.metadata
from pathlib import Path


def load_pi05_checkpoint(policy_class, config, checkpoint, device):
    """Require a complete local checkpoint and strict native conversion on the target device."""
    import torch
    from safetensors.torch import load_file

    weights = Path(checkpoint) / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing PI05 checkpoint weights: {weights}")
    with torch.device(device):
        policy = policy_class(config)
    converted = policy._convert_openpi_state_dict(load_file(str(weights), device="cpu"))
    policy.load_state_dict(converted, strict=True)
    return policy.to(device).eval()


def install_strict_loader():
    """Scope the compatibility shim to this native training subprocess."""
    if importlib.metadata.version("lerobot") != "0.7.0":
        raise ValueError("The PI05 compatibility adapter requires LeRobot 0.7.0")
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    def from_pretrained(cls, pretrained_name_or_path, *, config=None, strict=True, **kwargs):
        if not strict or not Path(pretrained_name_or_path).is_dir():
            raise ValueError("PI05 training requires strict loading of a verified local model")
        config = config or PreTrainedConfig.from_pretrained(str(pretrained_name_or_path))
        return load_pi05_checkpoint(cls, config, pretrained_name_or_path, config.device)

    # LeRobot 0.7's converter can return random weights after a loading error.
    # Keep its architecture/conversion/training, but make loading fail closed.
    PI05Policy.from_pretrained = classmethod(from_pretrained)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", required=True)
    args, _ = parser.parse_known_args()
    from .artifacts import read_json

    if read_json(args.config_path)["policy"]["type"] != "pi05":
        raise ValueError("The PI05 compatibility entry point accepts only PI05 training")
    install_strict_loader()
    from lerobot.scripts.lerobot_train import main as train

    train()


if __name__ == "__main__":
    main()
