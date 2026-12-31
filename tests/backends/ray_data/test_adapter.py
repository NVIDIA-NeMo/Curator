# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import TYPE_CHECKING, cast
from unittest import mock

import pytest
from ray.data import ActorPoolStrategy, TaskPoolStrategy

from nemo_curator.backends.base import NodeInfo, WorkerMetadata
from nemo_curator.backends.ray_data.adapter import RayDataStageAdapter
from nemo_curator.backends.ray_data.executor import RayDataExecutor
from nemo_curator.backends.utils import RayStageSpecKeys
from nemo_curator.stages.base import ProcessingStage, Resources
from nemo_curator.tasks import EmptyTask, FileGroupTask

if TYPE_CHECKING:
    from ray.data import Dataset


class RecordingDataset:
    """Minimal stand-in for Ray Data Dataset that records map_batches kwargs."""

    def __init__(self):
        self.fn: object = None
        self.map_batches_kwargs: dict[str, object] | None = None
        self.batch_size: int | None = None

    def map_batches(self, fn: object, *, batch_size: int | None = None, **kwargs: object):
        self.fn = fn
        self.batch_size = batch_size
        self.map_batches_kwargs = kwargs
        return self

    def repartition(self, **_: object):
        return self


class ConfigurableActorStage(ProcessingStage[EmptyTask, EmptyTask]):
    name = "configurable_actor"
    resources = Resources(cpus=2.0)
    batch_size = 7

    def __init__(
        self,
        ray_stage_spec: dict[str, object] | None = None,
        num_workers: int | None = None,
        num_workers_per_node: float | None = None,
    ):
        self._ray_stage_spec = ray_stage_spec or {}
        self._num_workers = num_workers
        self._num_workers_per_node = num_workers_per_node

    def ray_stage_spec(self) -> dict[str, object]:
        return {
            RayStageSpecKeys.IS_ACTOR_STAGE: True,
            **self._ray_stage_spec,
        }

    def num_workers(self) -> int | None:
        return self._num_workers

    def num_workers_per_node(self) -> float | None:
        return self._num_workers_per_node

    def process(self, task: EmptyTask) -> EmptyTask:
        return task


class ConfigurableTaskStage(ConfigurableActorStage):
    name = "configurable_task"
    resources = Resources(cpus=2.0)
    batch_size = 7

    def ray_stage_spec(self) -> dict[str, object]:
        return self._ray_stage_spec


class ConcurrentStage(ProcessingStage[FileGroupTask, FileGroupTask]):
    """Synchronize calls on a shared worker resource after recording per-call metrics."""

    def setup(self, worker_metadata: WorkerMetadata | None = None) -> None:
        self.barrier = Barrier(2, timeout=5)
        self._log_metric("setup", 1)

    def __getstate__(self) -> dict[str, object]:
        return {key: value for key, value in self.__dict__.items() if key != "barrier"}

    def process(self, task: FileGroupTask) -> FileGroupTask:
        self._log_metric("files", task.num_items)
        self.barrier.wait()
        return task


class TestRayDataStageAdapter:
    def test_concurrent_actor_shares_setup_but_isolates_calls(self) -> None:
        stage = ConcurrentStage().with_(num_workers=3, ray_stage_spec={"actor_concurrency": 2})
        dataset = RecordingDataset()
        kwargs = _map_batches_kwargs(stage, dataset=dataset)
        assert kwargs["compute"] == ActorPoolStrategy(
            size=3, max_tasks_in_flight_per_actor=2, enable_true_multi_threading=True
        )
        assert kwargs["max_concurrency"] == 2
        assert isinstance(dataset.fn, type)
        with mock.patch(
            "nemo_curator.backends.ray_data.adapter.get_worker_metadata_and_node_id",
            return_value=(NodeInfo(), WorkerMetadata()),
        ):
            actor = dataset.fn()

        tasks = [FileGroupTask(dataset_name="files", data=["file"] * count) for count in (1, 2)]
        for task in tasks:
            task._set_task_id("parent", task.num_items)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(actor, [{"item": [task]} for task in tasks]))

        for count, result in enumerate(results, start=1):
            (output,) = result["item"]
            assert output.task_id == f"parent_{count}_0"
            (stats,) = output._stage_perf
            assert stats.num_items_processed == count
            assert stats.custom_metrics == {"files": count}
        assert actor.stage._consume_custom_metrics() == {"setup": 1}

    @pytest.mark.usefixtures("shared_ray_client")
    def test_ray_data_runs_concurrent_calls_on_one_actor(self) -> None:
        stage = ConcurrentStage().with_(num_workers=1, ray_stage_spec={RayStageSpecKeys.ACTOR_CONCURRENCY: 2})
        tasks = [FileGroupTask(dataset_name="files", data=["file"] * count) for count in (1, 2)]
        results = RayDataExecutor().execute(stages=[stage], initial_tasks=tasks)
        assert sorted(task.num_items for task in results) == [1, 2]

    def test_serial_actor_preserves_remote_concurrency_without_enabling_threading(self) -> None:
        kwargs = _map_batches_kwargs(
            ConfigurableActorStage(
                {RayStageSpecKeys.ACTOR_CONCURRENCY: 1, RayStageSpecKeys.RAY_REMOTE_ARGS: {"max_concurrency": 3}}
            )
        )
        assert kwargs["compute"] == ActorPoolStrategy()
        assert kwargs["max_concurrency"] == 3

    @pytest.mark.parametrize("value", [True, False, 0, -1, 2.0, "2", None])
    def test_invalid_actor_concurrency(self, value: object) -> None:
        stage = ConfigurableActorStage({RayStageSpecKeys.ACTOR_CONCURRENCY: value}, num_workers=1)
        with pytest.raises(ValueError, match=r"actor_concurrency.*positive integer"):
            _map_batches_kwargs(stage)

    @pytest.mark.parametrize("stage", [ConfigurableTaskStage(num_workers=2), ConfigurableActorStage()])
    def test_actor_concurrency_requires_fixed_actor_pool(self, stage: ProcessingStage) -> None:
        with pytest.raises(ValueError, match=r"actor_concurrency.*fixed-size.*actor pool"):
            _map_batches_kwargs(stage.with_(ray_stage_spec={RayStageSpecKeys.ACTOR_CONCURRENCY: 2}))

    @pytest.mark.parametrize(
        "key",
        [
            "max_concurrency",
            "concurrency",
            "enable_true_multi_threading",
            "max_tasks_in_flight_per_actor",
            "ray_remote_args_fn",
        ],
    )
    def test_actor_concurrency_rejects_remote_overrides(self, key: str) -> None:
        stage = ConfigurableActorStage(
            {RayStageSpecKeys.ACTOR_CONCURRENCY: 2, RayStageSpecKeys.RAY_REMOTE_ARGS: {key: 3}}, num_workers=1
        )
        with pytest.raises(ValueError, match=key):
            _map_batches_kwargs(stage)

    def test_process_dataset_uses_compute_for_actor_stages_and_ray_default_for_task_stages(self):
        fixed_actor_kwargs = _map_batches_kwargs(ConfigurableActorStage(num_workers=3))
        autoscaling_actor_kwargs = _map_batches_kwargs(
            ConfigurableActorStage(
                ray_stage_spec={
                    RayStageSpecKeys.MIN_WORKERS: 2,
                    RayStageSpecKeys.MAX_WORKERS: 8,
                    RayStageSpecKeys.INITIAL_WORKERS: 4,
                }
            )
        )
        task_kwargs = _map_batches_kwargs(ConfigurableTaskStage())

        assert fixed_actor_kwargs["compute"] == ActorPoolStrategy(size=3)
        assert autoscaling_actor_kwargs["compute"] == ActorPoolStrategy(min_size=2, max_size=8, initial_size=4)
        assert "compute" not in task_kwargs
        for kwargs in (fixed_actor_kwargs, autoscaling_actor_kwargs, task_kwargs):
            assert "concurrency" not in kwargs

    def test_task_stage_uses_task_pool_strategy_for_num_workers(self):
        task_kwargs = _map_batches_kwargs(ConfigurableTaskStage(num_workers=3))

        assert task_kwargs["compute"] == TaskPoolStrategy(size=3)

    def test_task_stage_warns_on_actor_pool_sizing_keys(self):
        stage = ConfigurableTaskStage(
            ray_stage_spec={
                RayStageSpecKeys.MIN_WORKERS: 2,
                RayStageSpecKeys.MAX_WORKERS: 8,
                RayStageSpecKeys.INITIAL_WORKERS: 4,
            },
        )

        with mock.patch("nemo_curator.backends.ray_data.adapter.logger.warning") as mock_warning:
            task_kwargs = _map_batches_kwargs(stage)

        assert "compute" not in task_kwargs
        mock_warning.assert_called_once()
        assert "Ignoring ray_stage_spec worker sizing keys" in mock_warning.call_args.args[0]

    @pytest.mark.parametrize(
        ("stage", "expected"),
        [
            (ConfigurableTaskStage(num_workers_per_node=2), TaskPoolStrategy(size=6)),
            (ConfigurableActorStage(num_workers_per_node=2), ActorPoolStrategy(size=6)),
        ],
    )
    def test_num_workers_per_node_sizes_and_spreads_pool(self, stage: ProcessingStage, expected: object):
        with mock.patch("nemo_curator.backends.ray_data.adapter.get_alive_ray_node_count", return_value=3):
            kwargs = _map_batches_kwargs(stage)

        assert kwargs["compute"] == expected
        assert kwargs["scheduling_strategy"] == "SPREAD"

    def test_num_workers_per_node_passes_ignore_head_node_to_node_count(self):
        stage = ConfigurableTaskStage(num_workers_per_node=2)

        with mock.patch(
            "nemo_curator.backends.ray_data.adapter.get_alive_ray_node_count", return_value=2
        ) as mock_count:
            kwargs = _map_batches_kwargs(stage, ignore_head_node=True)

        mock_count.assert_called_once_with(ignore_head_node=True)
        assert kwargs["compute"] == TaskPoolStrategy(size=4)

    def test_num_workers_per_node_preserves_scheduling_strategy_override(self):
        stage = ConfigurableTaskStage(
            ray_stage_spec={RayStageSpecKeys.RAY_REMOTE_ARGS: {"scheduling_strategy": "DEFAULT"}},
            num_workers_per_node=2,
        )

        with mock.patch("nemo_curator.backends.ray_data.adapter.get_alive_ray_node_count", return_value=3):
            kwargs = _map_batches_kwargs(stage)

        assert kwargs["scheduling_strategy"] == "DEFAULT"

    def test_num_workers_per_node_rejects_no_alive_nodes(self):
        stage = ConfigurableTaskStage(num_workers_per_node=2)

        with (
            mock.patch("nemo_curator.backends.ray_data.adapter.get_alive_ray_node_count", return_value=0),
            pytest.raises(ValueError, match="No alive Ray nodes"),
        ):
            _map_batches_kwargs(stage)

    def test_source_fanout_task_stage_uses_task_pool_strategy_for_single_worker_default(self):
        stage = ConfigurableTaskStage(
            ray_stage_spec={RayStageSpecKeys.IS_FANOUT_STAGE: True},
            num_workers=1,
        )

        with mock.patch("nemo_curator.backends.ray_data.adapter.logger.warning") as mock_warning:
            task_kwargs = _map_batches_kwargs(stage)

        assert task_kwargs["compute"] == TaskPoolStrategy(size=1)
        mock_warning.assert_not_called()

    def test_process_dataset_rejects_managed_ray_remote_args(self):
        stage = ConfigurableActorStage(
            ray_stage_spec={
                RayStageSpecKeys.RAY_REMOTE_ARGS: {"compute": ActorPoolStrategy(size=2)},
            }
        )

        with pytest.raises(ValueError, match="must not override Curator-managed map_batches arguments"):
            _map_batches_kwargs(stage)

    def test_build_resource_kwargs_uses_ray_num_cpus_from_spec_over_resources_cpus(self):
        stage = ConfigurableActorStage(ray_stage_spec={RayStageSpecKeys.RAY_NUM_CPUS: 1.0})
        kwargs = _map_batches_kwargs(stage)
        assert kwargs["num_cpus"] == 1.0

    def test_build_resource_kwargs_falls_back_to_resources_cpus_when_ray_num_cpus_absent(self):
        stage = ConfigurableActorStage()
        kwargs = _map_batches_kwargs(stage)
        assert kwargs["num_cpus"] == stage.resources.cpus


def _map_batches_kwargs(
    stage: ProcessingStage, ignore_head_node: bool = False, *, dataset: RecordingDataset | None = None
) -> dict[str, object]:
    dataset = dataset or RecordingDataset()
    RayDataStageAdapter(stage, ignore_head_node=ignore_head_node).process_dataset(cast("Dataset", dataset))
    assert dataset.map_batches_kwargs is not None
    assert dataset.batch_size == stage.batch_size
    return dataset.map_batches_kwargs
