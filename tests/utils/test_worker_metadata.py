# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import os
from pathlib import Path

import pytest

from nemo_curator.backends.base import BaseExecutor, BaseStageAdapter, NodeInfo, WorkerMetadata
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import FileGroupTask
from nemo_curator.tasks.utils import TaskPerfUtils
from nemo_curator.utils import worker_metadata as observations


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """Structured metadata tests use actual stages in the current process."""


class Work(ProcessingStage):
    name = "actual_work"

    def process(self, task: FileGroupTask) -> FileGroupTask:
        task._metadata["did_work"] = True
        return task


class SerialExecutor(BaseExecutor):
    def execute(self, stages: list, initial_tasks: list | None = None) -> list:
        tasks = initial_tasks
        for stage in stages:
            tasks = BaseStageAdapter(stage).process_batch(tasks)
        return tasks


def test_observation_uses_worker_metadata_and_normal_task_export(tmp_path: Path):
    stage = Work()
    adapter = BaseStageAdapter(stage)
    metadata = WorkerMetadata(worker_id="actual-worker")
    adapter.setup_on_node(NodeInfo(node_id="actual-node"), metadata)
    adapter.setup(metadata)
    task = FileGroupTask(dataset_name="test", data=["file"])
    with observations.collect_worker_metadata() as scope, observations.bind_worker_metadata([stage]):
        results = adapter.process_batch([task])
        repeated = adapter.process_batch([FileGroupTask(dataset_name="test", data=["file"])])
    assert results[0]._metadata["did_work"]
    assert stage.worker_metadata_collection is None
    assert metadata.observations["pid"] == os.getpid()
    assert metadata.observations["affinity"] == sorted(os.sched_getaffinity(0))
    exported = TaskPerfUtils.collect_worker_metadata([*results, *copy.deepcopy(repeated)], scope)
    assert len(exported) == 1
    assert exported[0]["worker_id"] == "actual-worker"
    assert exported[0]["node_id"] == "actual-node"
    assert exported[0]["stage"] == stage.name
    assert metadata.to_dict()["observations"] is metadata.observations
    assert json.loads(json.dumps(exported)) == exported
    assert not list(tmp_path.iterdir())
    assert not any("worker_metadata" in name for name in TaskPerfUtils.aggregate_task_metrics(results))
    assert all(isinstance(value, float) for value in TaskPerfUtils.aggregate_task_metrics(results).values())


def test_disabled_collection_does_not_observe(monkeypatch: pytest.MonkeyPatch):
    def forbidden() -> dict:
        message = "disabled capture must not observe"
        raise AssertionError(message)

    monkeypatch.setattr(observations, "observe_process", forbidden)
    result = BaseStageAdapter(Work()).process_batch([FileGroupTask(dataset_name="test", data=["file"])])
    assert result[0]._metadata["did_work"]
    assert TaskPerfUtils.collect_worker_metadata(result) == []


def test_error_cached_once_and_workload_preserved(monkeypatch: pytest.MonkeyPatch):
    calls = []

    def broken() -> dict:
        calls.append(True)
        message = "observer unavailable"
        raise RuntimeError(message)

    monkeypatch.setattr(observations, "observe_process", broken)
    stage = Work()
    adapter = BaseStageAdapter(stage)
    with observations.collect_worker_metadata() as scope, observations.bind_worker_metadata([stage]):
        for _ in range(3):
            result = adapter.process_batch([FileGroupTask(dataset_name="test", data=["file"])])
            assert result[0]._metadata["did_work"]
    assert len(calls) == 1
    assert (
        TaskPerfUtils.collect_worker_metadata(result, scope)[0]["observations"]["error"]
        == "RuntimeError: observer unavailable"
    )


def test_pipeline_context_restores_and_scopes_nested_samples():
    stage = Work()
    pipeline = Pipeline("actual", stages=[stage])
    executor = SerialExecutor()
    with observations.collect_worker_metadata() as outer:
        first = pipeline.run(executor, [FileGroupTask(dataset_name="test", data=["file"])])
        with observations.collect_worker_metadata() as inner:
            second = pipeline.run(executor, first)
        third = pipeline.run(executor, second)
    assert len(TaskPerfUtils.collect_worker_metadata(third, outer)) == 1
    assert len(TaskPerfUtils.collect_worker_metadata(third, inner)) == 1
    assert stage.worker_metadata_collection is None
    last = pipeline.run(executor, [FileGroupTask(dataset_name="test", data=["file"])])
    assert TaskPerfUtils.collect_worker_metadata(last) == []


def test_dropped_outputs_do_not_fabricate_worker_samples():
    class Drop(Work):
        def process(self, task: FileGroupTask) -> None:
            return None

    stage = Drop()
    with observations.collect_worker_metadata() as scope, observations.bind_worker_metadata([stage]):
        result = BaseStageAdapter(stage).process_batch([FileGroupTask(dataset_name="test", data=["file"])])
    assert result == []
    assert TaskPerfUtils.collect_worker_metadata(result, scope) == []


def test_stage_flags_restored_after_failure():
    stage = Work()
    message = "deliberate failure"
    with (
        observations.collect_worker_metadata(),
        pytest.raises(RuntimeError, match="deliberate failure"),
        observations.bind_worker_metadata([stage]),
    ):
        raise RuntimeError(message)
    assert stage.worker_metadata_collection is None


def test_export_excludes_backend_specific_allocation():
    allocation = object()
    metadata = WorkerMetadata(worker_id="known-worker", allocation=allocation)
    assert json.loads(json.dumps(metadata.to_dict()))["worker_id"] == "known-worker"
    assert "allocation" not in metadata.to_dict()
    assert metadata.allocation is allocation
