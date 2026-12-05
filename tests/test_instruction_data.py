"""Long authored instructions survive verified episode loading and saved budgets."""

import numpy as np
import pytest
from robogogogo.workbench.contracts import EnvironmentSpec, Observation, StepResult, TaskConfig
from robogogogo.workbench.episodes import EpisodeWriter

from robopolicy.artifacts import canonical_contract, contract_hash, sha256, write_json
from robopolicy.data import load_frames, tokenize
from robopolicy.model import GoalBC


@pytest.mark.parametrize(
    "instruction", ["Reach the red block.", "; ".join(["reach the red block"] * 8)]
)
def test_instruction_budget_matches_verified_data_and_saved_processors(tmp_path, instruction):
    spec = EnvironmentSpec(
        TaskConfig("test", "composed", instruction, max_steps=1),
        "1",
        ("q",),
        ("u",),
        (-1.0,),
        (1.0,),
        {"representation": "test"},
        {"top": (32, 32, 3)},
    )
    rows = []
    for split, seed in (("train", 0), ("validation", 100000)):

        def observation(index):
            return Observation(
                np.array([0.0], np.float32), {"top": np.zeros((32, 32, 3), np.uint8)}, index / 20
            )

        writer = EpisodeWriter(
            tmp_path,
            spec,
            observation(0),
            seed=seed,
            policy={"runtime": {"effective_instruction": instruction}},
        )
        path = tmp_path / (split + ".zip")
        try:
            writer.append([0.0], StepResult(observation(1), 0.0, True, False, True))
            writer.save(path, end_reason="terminated")
        finally:
            writer.close()
        rows.append(
            dict(
                path=path.name,
                sha256=sha256(path),
                split=split,
                layout_seed=seed,
                instruction=instruction,
                steps=1,
                success=True,
            )
        )
    contract = canonical_contract(spec.to_dict())
    write_json(
        tmp_path / "dataset.json",
        dict(
            schema="robopolicy-dataset-v1",
            complete=True,
            camera="top",
            episodes=rows,
            contract=contract,
            contract_sha256=contract_hash(contract),
        ),
    )
    train, processor, _ = load_frames(tmp_path, split="train")
    validation, _, _ = load_frames(tmp_path, split="validation", processor=processor)
    assert processor["max_tokens"] == max(16, len(instruction.split()))
    assert train["tokens"].shape == validation["tokens"].shape == (1, processor["max_tokens"])
    model = GoalBC(
        state_dim=1, action_dim=1, vocab_size=len(processor["vocabulary"]), image_shape=(3, 32, 32)
    )
    assert model(train["rgb"].float() / 255, train["state"], train["tokens"]).shape == (1, 1)
    if len(instruction.split()) > 16:
        with pytest.raises(ValueError, match="token budget"):
            tokenize(instruction, {**processor, "max_tokens": 16})
