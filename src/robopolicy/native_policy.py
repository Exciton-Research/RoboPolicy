"""Serve a verified local robomimic artifact through the model-process protocol."""

import argparse
import base64
import contextlib
import io
import json
import sys

import numpy as np
from PIL import Image

from .robomimic_backend import load_native_checkpoint, verified_checkpoint


class NativePolicy:
    def __init__(self, artifact, *, device="cpu"):
        import torch
        from robomimic.utils import file_utils

        _, metadata, checkpoint, self.definition = verified_checkpoint(artifact)
        torch.set_num_threads(4)
        self.torch = torch
        self.policy, _ = file_utils.policy_from_checkpoint(
            ckpt_dict=load_native_checkpoint(checkpoint), device=torch.device(device)
        )
        self.shapes = self.definition["shape_metadata"]["all_shapes"]
        modalities = self.definition["observation_modalities"]
        self.rgb_keys = modalities.get("rgb", [])
        self.state_keys = sorted(key for key in self.shapes if key not in self.rgb_keys)
        self.definition_hash = metadata["environment_sha256"]
        self.metadata = {
            "family": "robomimic " + metadata["policy_type"],
            "state_policy": True,
            "uses_instruction": False,
            "privileged_state": any(not key.startswith("robot") for key in self.state_keys),
            "observation_scope": self.definition["observation_scope"],
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "source_checkpoint_sha256": metadata.get(
                "source_checkpoint_sha256", metadata["checkpoint_sha256"]
            ),
            "source_revision": metadata["source"]["revision"],
            "dataset_repo": metadata["source"]["repo_id"],
            "device": device,
        }
        self.ready = False

    def reset(self, environment, seed):
        expected_names = [
            f"{key}.{i}" for key in self.state_keys for i in range(int(np.prod(self.shapes[key])))
        ]
        meta = environment.get("task_metadata", {})
        kwargs = self.definition["env_metadata"]["env_kwargs"]
        dimensions = self.definition["shape_metadata"]["ac_dim"]
        if (
            meta.get("robomimic_definition_sha256") != self.definition_hash
            or list(environment.get("state_names", [])) != expected_names
            or list(environment["action_names"])
            != [f"native.action_{i}" for i in range(dimensions)]
            or environment["action_semantics"].get("representation") != "robomimic_native"
            or environment["action_semantics"].get("controller_configs")
            != kwargs["controller_configs"]
            or environment["config"]["control_hz"] != kwargs["control_freq"]
            or list(environment["config"]["robots"]) != kwargs["robots"]
            or list(environment["action_low"]) != [-1.0] * dimensions
            or list(environment["action_high"]) != [1.0] * dimensions
        ):
            raise ValueError("Environment differs from the native checkpoint contract")
        if any(
            environment.get("runtime_versions", {}).get(name) != version
            for name, version in self.definition["runtime_versions"].items()
        ):
            raise ValueError("Native simulator version changed")
        for key in self.rgb_keys:
            _, height, width = self.shapes[key]
            if list(environment["camera_shapes"].get(key, [])) != [height, width, 3]:
                raise ValueError("Native policy camera shape changed")
        self.torch.manual_seed(seed)
        np.random.seed(seed % 2**32)
        self.policy.start_episode()
        self.ready = True

    def act(self, request):
        if not self.ready:
            raise ValueError("Validate the environment before control")
        state = np.asarray(request["state"], dtype=np.float32)
        count = sum(int(np.prod(self.shapes[key])) for key in self.state_keys)
        if state.shape != (count,) or not np.isfinite(state).all():
            raise ValueError("Native policy state shape or values changed")
        observation, offset = {}, 0
        for key in self.state_keys:
            size = int(np.prod(self.shapes[key]))
            observation[key] = state[offset : offset + size].reshape(self.shapes[key])
            offset += size
        for key in self.rgb_keys:
            camera = request["images"][key]
            if camera["encoding"] != "png":
                raise ValueError("Native cameras require lossless PNG")
            with Image.open(io.BytesIO(base64.b64decode(camera["data"], validate=True))) as frame:
                pixels = np.array(frame.convert("RGB"))
            if list(pixels.transpose(2, 0, 1).shape) != self.shapes[key]:
                raise ValueError("Native policy image shape changed")
            # RolloutPolicy owns preprocessing; it expects native HWC uint8.
            observation[key] = pixels
        with self.torch.inference_mode():
            action = np.asarray(self.policy(ob=observation), dtype=np.float32)
        if (
            action.shape != (self.definition["shape_metadata"]["ac_dim"],)
            or not np.isfinite(action).all()
        ):
            raise ValueError("Native policy returned invalid actions")
        return np.clip(action, -1, 1).tolist()


def serve(artifact, device="cpu"):
    with contextlib.redirect_stdout(sys.stderr):
        policy = NativePolicy(artifact, device=device)
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request["type"] == "reset":
                    policy.reset(request["environment"], request["seed"])
                    response = {"ready": True, "metadata": policy.metadata}
                elif request["type"] == "observation":
                    response = {"action": policy.act(request)}
                else:
                    raise ValueError("Unknown protocol message")
            response["id"] = request["id"]
        except Exception as error:
            response = {
                "id": request.get("id") if isinstance(request, dict) else None,
                "error": f"{type(error).__name__}: {error}",
            }
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    serve(args.artifact, device=args.device)
