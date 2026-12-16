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

import time
from typing import Any

import ray
from loguru import logger
from ray.actor import ActorHandle
from ray.data import DataContext, Dataset

from nemo_curator.backends.base import BaseExecutor
from nemo_curator.backends.failed_task_markers import failed_task_runtime_env_vars
from nemo_curator.backends.utils import (
    execute_setup_on_node,
    get_available_cpu_gpu_resources,
    register_loguru_serializer,
)
from nemo_curator.core.serve import is_inference_server_active
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import EmptyTask, Task

from .adapter import RayDataStageAdapter, TeardownTracker
from .diagnostics import DiagnosticsInstallStatus, install_ray_data_diagnostics
from .utils import get_gpu_actor_initial_workers, is_ray_data_actor_stage

# How long to wait, after the pipeline finishes, for actor stages to run ``teardown``.
TEARDOWN_TIMEOUT_S = 60.0


class RayDataExecutor(BaseExecutor):
    """Ray Data-based executor for pipeline execution.

    This executor:
    1. Executes setup on Ray nodes for all stages
    2. Converts initial tasks to Ray Data dataset
    3. Applies each stage as a Ray Data transformation (as a task or actor in map_batches)
    4. Returns final results as a list of tasks
    """

    def __init__(self, config: dict[str, Any] | None = None, ignore_head_node: bool = False):
        """Initialize the executor.

        Args:
            config (dict[str, Any], optional): Configuration dictionary.
            ignore_head_node (bool, optional): Whether to skip the Ray head node for
                ``setup_on_node`` and per-node worker-count calculations. Ray Data controls
                ``map_batches`` placement, so this flag does not force workers away from
                the head node.
        """
        super().__init__(config, ignore_head_node)

    def execute(self, stages: list[ProcessingStage], initial_tasks: list[Task] | None = None) -> list[Task]:
        """Execute the pipeline stages using Ray Data.

        Args:
            stages (list[ProcessingStage]): List of processing stages to execute
            initial_tasks (list[Task], optional): Initial tasks to process (can be None for empty start)

        Returns:
            list[Task]: List of final processed tasks
        """
        if not stages:
            return []

        diagnostics_status = install_ray_data_diagnostics()
        if diagnostics_status is DiagnosticsInstallStatus.UNSUPPORTED:
            logger.warning(
                f"Ray Data scheduler diagnostics are unavailable for Ray {ray.__version__}; continuing without them."
            )

        register_loguru_serializer()
        # This prevents verbose logging from Ray Data about serialization of the dataclass
        DataContext.get_current().enable_fallback_to_arrow_object_ext_type = True
        execution_options = DataContext.get_current().execution_options
        previous_resource_limits = execution_options.resource_limits
        # Initialize with initial tasks if provided, otherwise start with EmptyTask
        tasks: list[Task] = initial_tasks or [EmptyTask()]
        output_tasks: list[Task] = []
        # When runtime_env with pip is used, Ray's pip plugin sets up per-stage virtualenvs
        # lazily on first task dispatch by cloning the current virtualenv. The NeMo Curator
        # container's /opt/venv is created with `uv venv --seed` so pip is available in clones.
        try:
            # Initialize ray and explicitly set NOSET to empty
            # This ensures if Xenna was used before which was setting NOSET, we end up overriding it.
            ray.init(
                ignore_reinit_error=True,
                runtime_env={
                    "env_vars": {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "", **failed_task_runtime_env_vars()}
                },
            )

            _, available_gpus = get_available_cpu_gpu_resources(ignore_head_node=self.ignore_head_node)
            # Ray Data budgets against total cluster GPUs; leave out the ones the server holds. Never raise the
            # user's GPU limit, and keep their exclude_resources (Ray Data rejects both set for one resource).
            if is_inference_server_active() and not execution_options.exclude_resources.gpu:
                gpu_limit = min(previous_resource_limits.gpu, available_gpus)
                execution_options.resource_limits = previous_resource_limits.copy(gpu=gpu_limit)
            initial_workers = get_gpu_actor_initial_workers(stages, available_gpus)
            teardown_tracker = TeardownTracker.remote() if any(map(_runs_teardown, stages)) else None

            # Convert tasks to dataset (after setting resource limits: datasets copy the DataContext)
            current_dataset = self._tasks_to_dataset(tasks)

            # Execute setup on node for all stages
            execute_setup_on_node(stages, ignore_head_node=self.ignore_head_node)
            logger.info(f"Setup on node complete for all stages. Starting Ray Data pipeline with {len(stages)} stages")

            # Process through each stage
            for i, stage in enumerate(stages):
                # TODO: add pipeline level config for verbosity
                logger.info(f"Processing stage {i + 1}/{len(stages)}: {stage}")
                logger.info(f"  CPU cores: {stage.resources.cpus}, GPU ratio: {stage.resources.gpus}")

                # Create adapter for this stage
                next_stage = stages[i + 1] if i + 1 < len(stages) else None
                adapter = RayDataStageAdapter(
                    stage,
                    ignore_head_node=self.ignore_head_node,
                    downstream_batch_size=next_stage.batch_size if next_stage is not None else None,
                    initial_workers=initial_workers[i],
                    teardown_tracker=teardown_tracker if _runs_teardown(stage) else None,
                )

                # Apply stage transformation
                current_dataset = adapter.process_dataset(current_dataset)
        except Exception as e:
            logger.error(f"Error during pipeline execution: {e}")
            raise
        else:
            # Convert final dataset back to tasks
            # TODO: add pipeline configuration to check if user wants to return last stages output to driver
            output_tasks = self._dataset_to_tasks(current_dataset)
            logger.info(f"Pipeline completed. Final results: {len(output_tasks)} tasks")
            if teardown_tracker is not None:
                _wait_for_teardown(teardown_tracker, TEARDOWN_TIMEOUT_S)
        finally:
            execution_options.resource_limits = previous_resource_limits
            # This ensures we unset all the env vars set above during initialize and kill the pending actors.
            ray.shutdown()
        return output_tasks

    def _tasks_to_dataset(self, tasks: list[Task]) -> Dataset:
        """Convert list of tasks to Ray Data dataset.

        Args:
            tasks: List of Task objects

        Returns:
            Ray Data dataset containing Task objects directly
        """
        # Create Ray Data dataset directly from Task objects
        return ray.data.from_items(tasks, override_num_blocks=len(tasks))

    def _dataset_to_tasks(self, dataset: Dataset) -> list[Task]:
        """Convert Ray Data dataset back to list of tasks.

        Args:
            dataset: Ray Data dataset containing Task objects

        Returns:
            List of Task objects
        """
        # Get all items from dataset
        items = dataset.take_all()

        # Handle the fact that Ray Data might return different formats
        tasks = []
        for item in items:
            tasks.append(item["item"])
        return tasks


def _runs_teardown(stage: ProcessingStage) -> bool:
    """Whether the stage overrides ``teardown`` and runs in Ray Data actors (tasks keep no state)."""
    return type(stage).teardown is not ProcessingStage.teardown and is_ray_data_actor_stage(stage)


def _wait_for_teardown(teardown_tracker: ActorHandle, timeout_s: float) -> None:
    """Wait until every actor that finished setup has run teardown; ``ray.shutdown()`` would kill them first."""
    deadline = time.monotonic() + timeout_s
    while (pending := ray.get(teardown_tracker.num_pending.remote())) > 0:
        if time.monotonic() >= deadline:
            logger.warning(f"{pending} Ray Data actors did not finish teardown within {timeout_s}s.")
            return
        time.sleep(0.5)
