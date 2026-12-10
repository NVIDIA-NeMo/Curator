# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest

from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.tasks import EmptyTask, FileGroupTask
from nemo_curator.utils import benchmark_evidence as evidence


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """These real adapter/partitioner checks run in the current process."""


class Work(ProcessingStage):
    name = "actual_work"

    def process(self, task: FileGroupTask) -> FileGroupTask:
        task._metadata["did_work"] = True
        return task


def test_observation_comes_from_completed_stage_not_probe_actor(tmp_path: Path) -> None:
    stage = Work()
    stage._benchmark_capture = {"directory": str(tmp_path), "scope": "test", "pipeline": "real"}
    task = FileGroupTask(dataset_name="test", data=["file"])
    result = BaseStageAdapter(stage).process_batch([task])
    assert result[0]._metadata["did_work"]
    receipts = list(tmp_path.glob("worker-*.json"))
    assert len(receipts) == 1
    observed = json.loads(receipts[0].read_text())
    assert observed["pid"] == os.getpid()
    assert observed["affinity"] == sorted(os.sched_getaffinity(0))
    assert observed["stage"] == stage.name
    assert observed["stage_source_sha256"] == evidence.file_digest(__file__)
    BaseStageAdapter(stage).process_batch([task])
    assert len(list(tmp_path.glob("worker-*.json"))) == 1


def test_observer_error_preserves_actual_stage_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = Work()
    stage._benchmark_capture = {"directory": str(tmp_path), "scope": "error", "pipeline": "real"}

    def broken() -> dict:
        message = "observer unavailable"
        raise RuntimeError(message)

    monkeypatch.setattr(evidence, "observe_process", broken)
    result = BaseStageAdapter(stage).process_batch([FileGroupTask(dataset_name="test", data=["file"])])
    assert result[0]._metadata["did_work"]
    for _ in range(3):
        repeated = BaseStageAdapter(stage).process_batch([FileGroupTask(dataset_name="test", data=["file"])])
        assert repeated[0]._metadata["did_work"]
    assert len(list(tmp_path.glob("error-*.json"))) == 1


def test_partitioner_receipt_matches_emitted_limited_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, outputs = tmp_path / "input", tmp_path / "receipts"
    inputs.mkdir()
    for n in range(3):
        (inputs / f"{n}.jsonl").write_text('{"text":"hello"}\n')
    stage = FilePartitioningStage(str(inputs), files_per_partition=1, limit=1)
    monkeypatch.setattr(evidence, "active_capture", {"directory": str(outputs), "scope": "test"})
    evidence.bind_stages([stage], "actual_partition")
    tasks = stage.process(EmptyTask())
    receipt = json.loads(next(outputs.glob("selection-*.json")).read_text())
    assert [[row[0] for row in group] for group in receipt["groups"]] == [t.data for t in tasks]
    assert len(receipt["groups"]) == 1
    assert receipt["groups"][0][0][1] == Path(tasks[0].data[0]).stat().st_size
