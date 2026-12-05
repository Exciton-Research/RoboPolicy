"""Verified portable-episode loading; splits are by layout, never by frame."""

import numpy as np
import torch

from .artifacts import canonical_contract, contract_hash, relative_file, sha256
from .benchmark import dataset_manifest


def normalise_instruction(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 1000:
        raise ValueError("Instruction must contain 1–1000 characters")
    return " ".join(text.casefold().strip().rstrip(".").split())


def vocabulary(instructions):
    words = sorted({word for text in instructions for word in normalise_instruction(text).split()})
    return {"<pad>": 0, **{word: i + 1 for i, word in enumerate(words)}}


def tokenize(text, processor):
    text = normalise_instruction(text)
    if text not in processor["supported_instructions"]:
        raise ValueError(
            "Instruction is outside this checkpoint's supported set: "
            + "; ".join(processor["supported_instructions"])
        )
    words = text.split()
    if len(words) > processor["max_tokens"]:
        raise ValueError("Instruction exceeds checkpoint token budget")
    return np.array(
        [processor["vocabulary"][word] for word in words]
        + [0] * (processor["max_tokens"] - len(words)),
        dtype=np.int64,
    )


def load_frames(path, *, split, processor=None):
    from robogogogo.workbench.episodes import Episode

    path, manifest = dataset_manifest(path)
    rows = [row for row in manifest["episodes"] if row["split"] == split and row["success"] is True]
    if not rows:
        raise ValueError(f"No successful {split} episodes")
    if processor is None:
        instructions = sorted({normalise_instruction(row["instruction"]) for row in rows})
        processor = {
            "schema": "robopolicy-processor-v1",
            "supported_instructions": instructions,
            "vocabulary": vocabulary(instructions),
            "max_tokens": max(16, max(len(text.split()) for text in instructions)),
            "camera": manifest["camera"],
            "image_scale": 255.0,
        }
    images, states, actions, tokens, initials = [], [], [], [], []
    for row in rows:
        file = relative_file(path.parent, row["path"])
        if sha256(file) != row["sha256"]:
            raise ValueError(f"Dataset episode changed: {row['path']}")
        episode = Episode(file)
        if episode.summary()["success"] is not True:
            raise ValueError("Dataset index relabelled an unsuccessful episode")
        if contract_hash(canonical_contract(episode.spec.to_dict())) != manifest["contract_sha256"]:
            raise ValueError("Episode contract differs from the dataset")
        if episode.manifest["seed"] != row["layout_seed"] or episode.steps != row["steps"]:
            raise ValueError("Episode provenance differs from the index")
        instruction = episode.manifest["policy"]["runtime"]["effective_instruction"]
        if normalise_instruction(instruction) != normalise_instruction(row["instruction"]):
            raise ValueError("Episode instruction was relabelled")
        instruction_tokens = tokenize(instruction, processor)
        for index in range(episode.steps):
            images.append(episode.images(index)[processor["camera"]])
            states.append(episode.data["state"][index])
            actions.append(episode.data["action"][index])
            tokens.append(instruction_tokens)
            initials.append(index == 0)
    batch = {
        "rgb": torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous(),
        "state": torch.tensor(np.stack(states), dtype=torch.float32),
        "action": torch.tensor(np.stack(actions), dtype=torch.float32),
        "tokens": torch.tensor(np.stack(tokens), dtype=torch.int64),
        "initial": torch.tensor(initials, dtype=torch.bool),
    }
    return batch, processor, manifest
