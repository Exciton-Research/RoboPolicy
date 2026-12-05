"""Load only safe tensor artifacts and expose the explicit model input boundary."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .artifacts import canonical_contract, contract_hash, read_json, verify_artifact
from .data import tokenize
from .model import GoalBC
from .train import choose_device


class Policy:
    def __init__(self, checkpoint, *, device="cpu"):
        self.folder = Path(checkpoint)
        self.artifact = verify_artifact(self.folder)
        self.config = read_json(self.folder / "config.json")
        self.processor = read_json(self.folder / "processor.json")
        self.contract = read_json(self.folder / "environment.json")
        if (
            self.config.get("schema") != "robopolicy-checkpoint-v1"
            or self.config.get("architecture") != "goalbc-tiny"
        ):
            raise ValueError("Unsupported model architecture or checkpoint schema")
        if contract_hash(self.contract) != self.config["contract_sha256"]:
            raise ValueError("Checkpoint environment contract changed")
        self.device = choose_device(device)
        torch.set_num_threads(4)
        self.model = GoalBC(**self.config["model"]).to(self.device)
        self.model.load_state_dict(load_file(str(self.folder / "model.safetensors")))
        self.model.eval()
        self.metadata = {
            "family": "robopolicy GoalBC",
            "uses_instruction": True,
            "uses_privileged_state": self.config.get("uses_privileged_state", False),
            "language_scope": "Closed set of normalized training instructions; other text is rejected explicitly",
            "supported_instructions": self.processor["supported_instructions"],
            "dataset_sha256": self.config["dataset_sha256"],
            "model_sha256": self.artifact["files"]["model.safetensors"],
            "contract_sha256": self.config["contract_sha256"],
            "input_scope": self.config["observation_scope"],
            "device": str(self.device),
        }
        self.last_diagnostics = {}

    def validate_environment(self, environment):
        if contract_hash(canonical_contract(environment)) != self.config["contract_sha256"]:
            raise ValueError(
                "Robot, camera, state, action semantics or simulator geometry differ from the checkpoint's training contract"
            )

    def predict(self, *, rgb, state, instruction):
        tokens = tokenize(instruction, self.processor)
        rgb = np.asarray(rgb)
        state = np.asarray(state, dtype=np.float32)
        expected = self.config["model"]["image_shape"]
        if rgb.dtype != np.uint8 or list(rgb.shape) != [expected[1], expected[2], 3]:
            raise ValueError("RGB camera shape or dtype differs from the checkpoint")
        if state.shape != (self.config["model"]["state_dim"],) or not np.isfinite(state).all():
            raise ValueError("Robot state differs from the checkpoint")
        with torch.inference_mode():
            action = (
                self.model(
                    torch.from_numpy(rgb.copy())
                    .permute(2, 0, 1)
                    .contiguous()[None]
                    .to(self.device),
                    torch.from_numpy(state)[None].to(self.device),
                    torch.from_numpy(tokens)[None].to(self.device),
                )[0]
                .cpu()
                .numpy()
            )
        if not np.isfinite(action).all():
            raise FloatingPointError("Model produced nonfinite actions")
        self.last_diagnostics = {
            "language_input": {
                "instruction": instruction,
                "token_sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
                "token_count": int(np.count_nonzero(tokens)),
            }
        }
        self.metadata.update(self.last_diagnostics)
        return np.clip(action, self.contract["action_low"], self.contract["action_high"])
