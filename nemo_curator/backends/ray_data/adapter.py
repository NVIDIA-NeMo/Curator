# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import copy
import threading
from collections.abc import Callable
from typing import Any

from loguru import logger
from ray.data import ActorPoolStrategy, Dataset, TaskPoolStrategy

from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.backends.utils import (
    RayStageSpecKeys,
    get_configured_actor_pool_sizing_keys,
    get_num_workers_for_nodes,
    get_stage_num_workers_per_node,
    get_worker_metadata_and_node_id,
)
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.utils.ray_utils import get_alive_ray_node_count

from .utils import get_actor_compute_strategy_for_stage, is_actor_stage

CURATOR_MANAGED_MAP_BATCHES_KWARGS = {"compute", "max_calls", "num_cpus", "num_gpus"}


class RayDataStageAdapter(BaseStageAdapter):
    """Adapts ProcessingStage to Ray Data operations.

    This adapter converts stages to work with Ray Data datasets by:
    1. Working directly with Task objects (no dictionary conversion)
    2. Using Ray Data's map_batches for parallel processing
        a. If stage has both gpus and cpus specified, then we use actors
        b. If stage.setup is overridden, then we use actors
        c. Else we use tasks
    """

    def __init__(self, stage: ProcessingStage, ignore_head_node: bool = False):
        super().__init__(stage)
        self.ignore_head_node = ignore_head_node
        self._fused_stage: ProcessingStage | None = None

        self._batch_size = self.stage.batch_size
        if self._batch_size is None and self.stage.resources.gpus > 0:
            logger.warning(f"When using Ray Data, batch size is not set for GPU stage {self.stage}. Setting it to 1.")
            self._batch_size = 1

        # Go through all the keys in the ray_stage_spec and raise error if they are not in RayStageSpecKeys
        for key in self.stage.ray_stage_spec():
            if key not in {e.value for e in RayStageSpecKeys}:
                msg = f"Invalid key {key} in ray_stage_spec for stage {self.stage}"
                raise ValueError(msg)

    @property
    def batch_size(self) -> int | None:
        """Get the batch size for this stage."""
        return self._batch_size

    def _process_batch_internal(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Internal method that handles the actual batch processing logic.

        Args:
            batch: Dictionary with arrays/lists representing a batch of Task objects

        Returns:
            Dictionary with arrays/lists representing processed Task objects
        """
        tasks = batch["item"]
        results = self.process_batch(tasks)
        # Return the results as Ray Data expects them
        # For Task objects, we return them in the 'item' column
        return {"item": results}

    def _build_resource_kwargs(self, ray_stage_spec: dict) -> dict[str, float]:
        """Build num_cpus/num_gpus kwargs for map_batches.

        Checks ray_stage_spec for RAY_NUM_CPUS first so stages can request a
        different CPU reservation for Ray Data (e.g. cpus=1.0 to enable stage
        fusion) without changing resources.cpus used by other executors.
        """
        kwargs: dict[str, float] = {}
        ray_num_cpus = ray_stage_spec.get(RayStageSpecKeys.RAY_NUM_CPUS)
        if ray_num_cpus is not None:
            kwargs["num_cpus"] = ray_num_cpus  # type: ignore[reportArgumentType]
        elif self.stage.resources.cpus > 0:
            kwargs["num_cpus"] = self.stage.resources.cpus  # type: ignore[reportArgumentType]
        if self.stage.resources.gpus > 0:
            kwargs["num_gpus"] = self.stage.resources.gpus  # type: ignore[reportArgumentType]
        return kwargs

    def _total_pool_size(self) -> int | None:
        """Return the cluster-wide pool size implied by num_workers_per_node()."""
        num_workers_per_node = get_stage_num_workers_per_node(self.stage)
        if num_workers_per_node is None:
            return None

        node_count = get_alive_ray_node_count(ignore_head_node=self.ignore_head_node)
        if node_count <= 0:
            msg = f"No alive Ray nodes available for num_workers_per_node sizing on stage {self.stage.name}."
            raise ValueError(msg)
        return get_num_workers_for_nodes(num_workers_per_node, node_count, self.stage.name)

    def fuse_next_stage(self, following: ProcessingStage) -> bool:
        """Share the fan-in actor only when both stages declare support and keep default worker options."""
        if (
            _allows_fan_in_fusion(self.stage)
            and _allows_fan_in_fusion(following)
            and self.stage.ray_stage_spec() == {RayStageSpecKeys.STREAMING_FAN_IN: True}
            and following.ray_stage_spec() == {RayStageSpecKeys.IS_FANOUT_STAGE: False}
            and not is_actor_stage(following)
        ):
            logger.info(f"Stage {following.name} runs inside the {self.stage.name} actor")
            self._fused_stage = following
            return True
        return False

    def _actor_pool_kwargs(self, ray_stage_spec: dict, total_pool_size: int | None) -> dict[str, Any]:
        if ray_stage_spec.get(RayStageSpecKeys.STREAMING_FAN_IN):
            retry_options = ray_stage_spec.get(RayStageSpecKeys.RAY_REMOTE_ARGS) or {}
            if any(retry_options.get(key, 0) != 0 for key in ("max_restarts", "max_task_retries")):
                msg = f"Streaming fan-in stage {self.stage.name} requires max_restarts=0 and max_task_retries=0."
                raise ValueError(msg)
            # One actor has to see every task. Losing its in-memory state fails the run.
            return {"compute": ActorPoolStrategy(size=1), "max_restarts": 0, "max_task_retries": 0}
        if total_pool_size is not None:
            return {"compute": ActorPoolStrategy(size=total_pool_size)}
        return {"compute": get_actor_compute_strategy_for_stage(self.stage)}

    def process_dataset(self, dataset: Dataset) -> Dataset:
        """Process a Ray Data dataset through this stage.

        Args:
            dataset (Dataset): Ray Data dataset containing Task objects

        Returns:
            Dataset: Processed Ray Data dataset
        """
        ray_stage_spec = self.stage.ray_stage_spec()
        stage_is_actor = ray_stage_spec.get(RayStageSpecKeys.STREAMING_FAN_IN) or ray_stage_spec.get(
            RayStageSpecKeys.IS_ACTOR_STAGE, is_actor_stage(self.stage)
        )
        total_pool_size = self._total_pool_size()

        if stage_is_actor:
            map_batches_fn = create_actor_from_stage(self.stage, self._fused_stage)
            map_batches_kwargs = self._actor_pool_kwargs(ray_stage_spec, total_pool_size)
        else:
            map_batches_fn = create_task_from_stage(self.stage)
            map_batches_kwargs = {}

            actor_pool_sizing_keys = get_configured_actor_pool_sizing_keys(ray_stage_spec)
            if actor_pool_sizing_keys:
                logger.warning(
                    f"Ignoring ray_stage_spec worker sizing keys {actor_pool_sizing_keys} "
                    f"for Ray Data task stage {self.stage.name}; these keys only apply to actor stages."
                )

            num_workers = self.stage.num_workers()
            pool_size = total_pool_size if total_pool_size is not None else num_workers
            if pool_size is not None and pool_size > 0:
                map_batches_kwargs["compute"] = TaskPoolStrategy(size=pool_size)

            max_calls = ray_stage_spec.get(RayStageSpecKeys.MAX_CALLS_PER_WORKER)
            if max_calls is not None:
                map_batches_kwargs["max_calls"] = max_calls

        _configure_task_lookahead(self.stage, ray_stage_spec, dataset, map_batches_kwargs)

        map_batches_kwargs.update(self._build_resource_kwargs(ray_stage_spec))

        # Per-stage ray_remote_args (e.g. runtime_env with different pip versions per stage).
        ray_remote_args = copy.deepcopy(ray_stage_spec.get(RayStageSpecKeys.RAY_REMOTE_ARGS) or {})
        # If the stage declares runtime_env, forward it directly to Ray so Ray creates and
        # caches an isolated virtualenv for this stage's workers.
        if self.stage.runtime_env:
            ray_remote_args["runtime_env"] = self.stage.runtime_env

        colliding_ray_remote_args = sorted(CURATOR_MANAGED_MAP_BATCHES_KWARGS & ray_remote_args.keys())
        if colliding_ray_remote_args:
            msg = (
                f"ray_remote_args for Ray Data stage {self.stage.name} must not override "
                f"Curator-managed map_batches arguments {colliding_ray_remote_args}."
            )
            raise ValueError(msg)

        if total_pool_size is not None:
            map_batches_kwargs["scheduling_strategy"] = "SPREAD"

        map_batches_kwargs.update(ray_remote_args)

        # Let Ray Data apply the selected compute strategy and resource requirements.
        logger.info(f"{self.stage.__class__.__name__} stage_is_actor={stage_is_actor} with {map_batches_kwargs=}")

        group_key = ray_stage_spec.get(RayStageSpecKeys.GROUP_BY_METADATA)
        if group_key is None:
            processed_dataset = dataset.map_batches(map_batches_fn, batch_size=self.batch_size, **map_batches_kwargs)  # type: ignore[reportArgumentType]
        else:
            processed_dataset = _process_metadata_groups(dataset, group_key, map_batches_fn, map_batches_kwargs)

        if ray_stage_spec.get(RayStageSpecKeys.IS_FANOUT_STAGE, False):
            processed_dataset = processed_dataset.repartition(target_num_rows_per_block=1)

        return processed_dataset


def _allows_fan_in_fusion(stage: ProcessingStage) -> bool:
    # A subclass can change worker setup or side effects. Only its own declaration opts it in.
    return (
        vars(type(stage)).get("_supports_fan_in_fusion", False)
        and not stage.runtime_env
        and stage.resources == ProcessingStage.resources
        and stage.batch_size == 1
        and stage.num_workers() is None
        and get_stage_num_workers_per_node(stage) is None
    )


def _configure_task_lookahead(stage: ProcessingStage, spec: dict, dataset: Dataset, kwargs: dict) -> None:
    if not spec.get(RayStageSpecKeys.TASK_LOOKAHEAD):
        return
    compute = kwargs.get("compute")
    supports_lookahead = isinstance(compute, ActorPoolStrategy) and callable(getattr(stage, "lookahead", None))
    if not supports_lookahead:
        msg = f"task_lookahead requires an actor stage with a callable lookahead method: {stage.name}."
        raise ValueError(msg)
    if "max_concurrency" in (spec.get(RayStageSpecKeys.RAY_REMOTE_ARGS) or {}):
        msg = f"ray_remote_args cannot override max_concurrency for task_lookahead stage {stage.name}."
        raise ValueError(msg)
    # Ray Data serializes an actor's calls by keeping the second task from the stage. The actor
    # adapter serializes them itself, after showing the stage that task.
    compute.enable_true_multi_threading = True
    if compute.min_size == compute.max_size:
        # A fixed pool keeps the default two tasks on each actor: the running one and the next.
        # An autoscaling pool needs Ray Data's larger default to reach its scale-up threshold.
        compute.max_tasks_in_flight_per_actor = dataset.context.max_tasks_in_flight_per_actor or 2
    kwargs["max_concurrency"] = 2


def _process_metadata_groups(dataset: Dataset, key: str, fn: Callable, kwargs: dict) -> Dataset:
    if not isinstance(key, str) or not key:
        msg = "group_by_metadata must be a nonempty metadata key"
        raise ValueError(msg)
    grouped = dataset.map_batches(_add_metadata_group_key, fn_kwargs={"key": key}, batch_format="numpy")
    return grouped.groupby("_curator_group_key").map_groups(fn, batch_format="numpy", **kwargs)


def _add_metadata_group_key(batch: dict[str, Any], *, key: str) -> dict[str, Any]:
    keys = [task._metadata.get(key) for task in batch["item"]]
    if any(not isinstance(value, str) or not value for value in keys):
        msg = f"Every grouped task must have a nonempty string in metadata[{key!r}]"
        raise ValueError(msg)
    return {"item": batch["item"], "_curator_group_key": keys}


def create_actor_from_stage(
    stage: ProcessingStage, fused_stage: ProcessingStage | None = None
) -> type[RayDataStageAdapter]:
    """Create a StageProcessor class with the proper stage name for display.

    A fused task stage processes this stage's results in the same actor, through its own adapter.
    """

    class RayDataStageActorAdapter(RayDataStageAdapter):
        """Simplified stateful processor that wraps a ProcessingStage for Ray Data."""

        def __init__(self):
            """Initialize the stage processor."""
            super().__init__(stage)
            self.setup_done = False
            node_info, worker_metadata = get_worker_metadata_and_node_id()
            self.setup_on_node(node_info, worker_metadata)
            self.setup(worker_metadata)
            self._fused_adapter = None if fused_stage is None else BaseStageAdapter(fused_stage)
            self._calls = None
            if stage.ray_stage_spec().get(RayStageSpecKeys.TASK_LOOKAHEAD):
                self._calls = threading.Condition()
                self._arrived = self._served = 0

        def _process_and_fuse(self, batch: dict[str, Any]) -> dict[str, Any]:
            results = self._process_batch_internal(batch)
            if self._fused_adapter is not None:
                results["item"] = [
                    out for task in results["item"] for out in self._fused_adapter.process_batch([task])
                ]
            return results

        def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
            if self._calls is None:
                return self._process_and_fuse(batch)
            # Accept the next task on arrival while keeping each processing call serialized.
            with self._calls:
                self.stage.lookahead(batch["item"])
                turn = self._arrived
                self._arrived += 1
                self._calls.wait_for(lambda: self._served == turn)
            try:
                return self._process_and_fuse(batch)
            finally:
                with self._calls:
                    self._served += 1
                    self._calls.notify_all()

    # Set the class name to match the stage name
    stage_name = stage.__class__.__name__ + "Actor"
    RayDataStageActorAdapter.__name__ = stage_name
    RayDataStageActorAdapter.__qualname__ = stage_name

    return RayDataStageActorAdapter


def create_task_from_stage(stage: ProcessingStage) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Create a named Ray Data stage adapter function.

    This creates a standalone function that wraps the stage processing logic
    with a clean name that doesn't include the class qualification.

    Args:
        stage (ProcessingStage): Processing stage to adapt

    Returns:
        Callable: A function that can be used directly with Ray Data's map_batches
    """
    # Create the adapter instance
    adapter = RayDataStageAdapter(stage)

    # Create a standalone function that wraps the adapter's processing logic
    def stage_map_fn(batch: dict[str, Any]) -> dict[str, Any]:
        """Dynamically named map function that processes a batch of Task objects."""
        return adapter._process_batch_internal(batch)

    # Set the function name to include the stage name with Task suffix
    stage_name = stage.__class__.__name__ + "Task"
    stage_map_fn.__name__ = stage_name
    stage_map_fn.__qualname__ = stage_name

    return stage_map_fn
