import json

import pytest

from robopolicy.artifacts import read_json, sha256, write_json
from robopolicy.lerobot_backend import episode_split, prepare_dataset
from robopolicy.upstream import load_recipe, train_upstream, verified_source


def test_split_is_by_episode_and_matches_upstream_per_task():
    rows = [{"episode_index": i, "tasks": ["lift" if i < 5 else "place"]} for i in range(10)]
    selected, train, validation = episode_split(rows, None, 0.2)
    assert train == [0, 1, 2, 3, 5, 6, 7, 8]
    assert validation == [4, 9]
    assert not set(train) & set(validation)
    assert set(selected) == set(train) | set(validation)
    with pytest.raises(ValueError):
        episode_split(rows, [0, 0], 0.2)


def test_training_statistics_exclude_held_out_episode(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root = tmp_path / "source"
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    write_json(
        root / "meta/info.json",
        {
            "codebase_version": "v3.0",
            "features": {"action": {"dtype": "float32"}, "observation.state": {"dtype": "float32"}},
        },
    )
    write_json(root / "meta/stats.json", {"action": {"mean": [999.0]}})
    pq.write_table(
        pa.Table.from_pylist([{"episode_index": i, "tasks": ["task"]} for i in range(3)]),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"episode_index": i, "action": [v], "observation.state": [v]}
                for i, v in ((0, 1.0), (0, 3.0), (1, 2.0), (1, 2.0), (2, 1000.0))
            ]
        ),
        root / "data/chunk-000/file-000.parquet",
    )
    report = prepare_dataset(root, tmp_path / "prepared", fraction=0.2)
    assert report["train_episodes"] == [0, 1]
    stats = read_json(tmp_path / "prepared/meta/stats.json")
    assert stats["action"]["mean"] == [2.0]
    assert read_json(root / "meta/stats.json")["action"]["mean"] == [999.0]
    assert report["training_transitions"] == 4


def source_fixture(root):
    (root / "data").mkdir(parents=True)
    (root / "data/test").write_text("data")
    source = {
        "format": "lerobot",
        "complete": True,
        "metadata_only": False,
        "repo_id": "lerobot/svla_so100_pickplace",
        "revision": "a" * 40,
        "downloaded_files": {"test": sha256(root / "data/test")},
    }
    write_json(root / "dataset-source.json", source)


def test_source_tampering_is_rejected_before_starting_worker(tmp_path):
    source_fixture(tmp_path)
    (tmp_path / "data/test").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        verified_source(tmp_path)
    with pytest.raises(ValueError, match="changed"):
        train_upstream("act-so100", tmp_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_failed_worker_leaves_explicit_status_and_log(tmp_path):
    source_fixture(tmp_path)
    with pytest.raises(RuntimeError, match="exited"):
        train_upstream("act-so100", tmp_path, tmp_path / "output", python="/bin/false")
    assert read_json(tmp_path / "output/run.json")["status"] == "failed"
    assert (tmp_path / "output/train.log").exists()


def test_custom_recipe_is_data_and_never_shell_text(tmp_path):
    recipe = load_recipe("act-so100")
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))
    assert load_recipe(str(path)) == recipe
    recipe["backend"] = "shell"
    path.write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="Unsupported"):
        load_recipe(str(path))


def test_failed_live_stdout_does_not_stop_native_log_or_training(tmp_path, monkeypatch):
    import errno
    import sys

    import robopolicy.upstream as upstream

    def full_stdout(*args, **kwargs):
        raise OSError(errno.EDQUOT, "external stdout quota exceeded")

    monkeypatch.setattr(upstream, "print", full_stdout, raising=False)
    command = [
        sys.executable,
        "-c",
        'import pathlib,sys; print("native output"); pathlib.Path(sys.argv[1]).write_text(\'{"status":"completed"}\')',
        str(tmp_path / "result.json"),
    ]
    result = upstream.run_worker(tmp_path, command, {"status": "running"})
    assert result["status"] == "completed"
    assert read_json(tmp_path / "run.json")["status"] == "completed"
    assert read_json(tmp_path / "run.json")["live_output_forwarding_failed"] is True
    assert "native output" in (tmp_path / "train.log").read_text()


def test_log_writer_failure_becomes_a_failed_run_not_a_stalled_pipe(tmp_path, monkeypatch):
    import errno
    import io
    import sys
    from pathlib import Path

    from robopolicy.upstream import run_worker

    class FullLog(io.StringIO):
        def write(self, text):
            raise OSError(errno.EDQUOT, "workspace log quota exceeded")

    original = Path.open

    def open_log(path, *args, **kwargs):
        return FullLog() if path.name == "train.log" else original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_log)
    with pytest.raises(RuntimeError, match="Unable to write native log"):
        run_worker(
            tmp_path, [sys.executable, "-c", 'print("native output")'], {"status": "running"}
        )
    assert read_json(tmp_path / "run.json")["status"] == "failed"


def test_frame_tasks_recover_missing_episode_metadata_and_split_each_task(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root = tmp_path / "source"
    (root / "meta/episodes").mkdir(parents=True)
    (root / "data").mkdir()
    write_json(
        root / "meta/info.json",
        {
            "codebase_version": "v3.0",
            "features": {"action": {"dtype": "float32"}, "observation.state": {"dtype": "float32"}},
        },
    )
    write_json(root / "meta/stats.json", {})
    import pandas as pd

    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"task_index": [0, 1]}, index=["task zero", "task one"])),
        root / "meta/tasks.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"episode_index": i} for i in range(6)]),
        root / "meta/episodes/episodes.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "episode_index": i,
                    "task_index": i // 3,
                    "action": [float(i)],
                    "observation.state": [float(i)],
                }
                for i in range(6)
            ]
        ),
        root / "data/data.parquet",
    )
    report = prepare_dataset(root, tmp_path / "prepared")
    assert report["train_episodes"] == [0, 1, 3, 4]
    assert report["validation_episodes"] == [2, 5]
    assert read_json(tmp_path / "prepared/meta/stats.json")["action"]["mean"] == [2.0]
    prepared = pq.read_table(tmp_path / "prepared/meta/episodes/episodes.parquet")
    assert prepared["tasks"].to_pylist() == [["task zero"]] * 3 + [["task one"]] * 3
    assert "tasks" not in pq.read_schema(root / "meta/episodes/episodes.parquet").names
    assert "meta/episodes/episodes.parquet" in report["derived_episode_metadata"]
