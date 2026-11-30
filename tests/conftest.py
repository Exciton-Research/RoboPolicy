import os
import sys

import pytest

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    pytest.importorskip("mujoco")
    pytest.importorskip("robogogogo")
    from robopolicy.benchmark import collect

    root = tmp_path_factory.mktemp("reference") / "data"
    collect(root, train_layouts=3, validation_layouts=1)
    return root


@pytest.fixture(scope="session")
def checkpoint(dataset, tmp_path_factory):
    from robopolicy.train import train

    return train(
        dataset,
        tmp_path_factory.mktemp("training") / "run",
        steps=4,
        batch_size=8,
        device="cpu",
        checkpoint_every=2,
    )
