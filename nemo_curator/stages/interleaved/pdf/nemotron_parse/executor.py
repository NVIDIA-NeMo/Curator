# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ray Data execution for page-budget PDF readers and their Parquet inventory."""

from __future__ import annotations

import copy
import threading
from typing import TYPE_CHECKING, Any

import ray
from loguru import logger
from ray.data import ActorPoolStrategy, DataContext, TaskPoolStrategy

from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.backends.failed_task_markers import failed_task_runtime_env_vars
from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.backends.ray_data.adapter import (
    CURATOR_MANAGED_MAP_BATCHES_KWARGS,
    RayDataStageAdapter,
    create_actor_from_stage,
    create_task_from_stage,
)
from nemo_curator.backends.ray_data.diagnostics import DiagnosticsInstallStatus, install_ray_data_diagnostics
from nemo_curator.backends.ray_data.utils import get_actor_compute_strategy_for_stage, is_actor_stage
from nemo_curator.backends.slurm_array import SLURM_ARRAY_ENABLED_ENV_VAR, resolve_slurm_array_config
from nemo_curator.backends.utils import RayStageSpecKeys, execute_setup_on_node, register_loguru_serializer
from nemo_curator.stages.interleaved.pdf.nemotron_parse._early_admission import EarlyAdmissionStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    PDFPageExecutionStage,
    output_inventory_scope,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import PDFPageBudgetValidationStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFMergeAndWriteStage
from nemo_curator.tasks import EmptyTask

if TYPE_CHECKING:
    from collections.abc import Callable

    from ray.data import Dataset

    from nemo_curator.stages.base import ProcessingStage
    from nemo_curator.tasks import Task


def _add_document_key(batch: dict[str, Any]) -> dict[str, Any]:
    keys = [task._metadata.get("pdf_document_id") for task in batch["item"]]
    if any(not isinstance(value, str) or not value for value in keys):
        msg = "Every PDF range must have a nonempty pdf_document_id"
        raise ValueError(msg)
    return {"item": batch["item"], "pdf_document_id": keys}


class _PDFRayStageAdapter(RayDataStageAdapter):
    """Build Ray operators that need PDF-specific actor options or grouping."""

    def process_dataset(self, dataset: Dataset) -> Dataset:
        stage = self.stage
        spec = stage.ray_stage_spec()
        total_workers = self._total_pool_size()
        kwargs: dict[str, Any] = {**self._build_resource_kwargs(spec)}
        worker: Callable
        if spec.get(RayStageSpecKeys.IS_ACTOR_STAGE, is_actor_stage(stage)):
            worker = create_actor_from_stage(stage)
            kwargs["compute"] = (
                ActorPoolStrategy(size=total_workers)
                if total_workers is not None
                else get_actor_compute_strategy_for_stage(stage)
            )
        else:
            worker = create_task_from_stage(stage)
            workers = stage.num_workers() if total_workers is None else total_workers
            if workers is not None and workers > 0:
                kwargs["compute"] = TaskPoolStrategy(size=workers)
            if (max_calls := spec.get(RayStageSpecKeys.MAX_CALLS_PER_WORKER)) is not None:
                kwargs["max_calls"] = max_calls

        remote = copy.deepcopy(spec.get(RayStageSpecKeys.RAY_REMOTE_ARGS) or {})
        if stage.runtime_env:
            remote["runtime_env"] = stage.runtime_env
        if collisions := sorted(CURATOR_MANAGED_MAP_BATCHES_KWARGS & remote.keys()):
            msg = f"ray_remote_args for Ray Data stage {stage.name} must not override Curator-managed map_batches arguments {collisions}."
            raise ValueError(msg)
        if total_workers is not None:
            kwargs["scheduling_strategy"] = "SPREAD"
        kwargs.update(remote)

        result = self._map_batches(dataset, worker, kwargs)
        if spec.get(RayStageSpecKeys.IS_FANOUT_STAGE, False):
            result = result.repartition(target_num_rows_per_block=1)
        return result

    def _map_batches(self, dataset: Dataset, fn: Callable, kwargs: dict[str, Any]) -> Dataset:
        return dataset.map_batches(fn, batch_size=self.batch_size, **kwargs)


class _PDFPageSourceAdapter(_PDFRayStageAdapter):
    def _map_batches(self, dataset: Dataset, fn: Callable, kwargs: dict[str, Any]) -> Dataset:
        # A pre-started Ray cluster may inherit Slurm array settings that differ from the driver.
        def complete_manifest_options(options: dict[str, Any]) -> dict[str, Any]:
            runtime_env = dict(options.get("runtime_env") or {})
            env_vars = {**(runtime_env.get("env_vars") or {}), SLURM_ARRAY_ENABLED_ENV_VAR: "0"}
            return {**options, "runtime_env": {**runtime_env, "env_vars": env_vars}}

        if (remote_args_fn := kwargs.get("ray_remote_args_fn")) is not None:

            def complete_manifest_remote_args() -> dict[str, Any]:
                remote = remote_args_fn()
                return complete_manifest_options(remote) if "runtime_env" in remote else remote

            kwargs["ray_remote_args_fn"] = complete_manifest_remote_args

        return super()._map_batches(dataset, fn, complete_manifest_options(kwargs))


class _PDFDocumentGroupAdapter(_PDFRayStageAdapter):
    def _map_batches(self, dataset: Dataset, fn: Callable, kwargs: dict[str, Any]) -> Dataset:
        keyed = dataset.map_batches(_add_document_key, batch_format="numpy")
        return keyed.groupby("pdf_document_id").map_groups(fn, batch_format="numpy", **kwargs)


def _validate_merge_retries(remote: dict[str, Any]) -> None:
    if any(remote.get(key, 0) != 0 for key in ("max_restarts", "max_task_retries")):
        msg = "Streaming PDF merge requires max_restarts=0 and max_task_retries=0"
        raise ValueError(msg)


class _PDFStreamingMergeAdapter(_PDFRayStageAdapter):
    def _map_batches(self, dataset: Dataset, fn: Callable, kwargs: dict[str, Any]) -> Dataset:
        # Ray Data enables restarts by default; this actor holds unfinished documents in memory.
        kwargs.update(max_restarts=0, max_task_retries=0)
        if (remote_args_fn := kwargs.get("ray_remote_args_fn")) is not None:
            # Ray applies these options after the static actor options.
            def checked_remote_args() -> dict[str, Any]:
                remote = remote_args_fn()
                _validate_merge_retries(remote)
                return remote

            kwargs["ray_remote_args_fn"] = checked_remote_args

        if isinstance(self.stage, PDFMergeAndWriteStage):

            class PDFMergeAndWriteActor(fn):
                def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
                    # The two component adapters each assign their task IDs and record their performance.
                    return {"item": self.stage.process_batch(batch["item"])}

            fn = PDFMergeAndWriteActor

        return super()._map_batches(dataset, fn, kwargs)


class PDFRenderAheadAdapter(_PDFRayStageAdapter):
    """Let the next parent start rendering while its actor finishes serving the current parent."""

    def _map_batches(self, dataset: Dataset, fn: Callable, kwargs: dict[str, Any]) -> Dataset:
        compute = kwargs.get("compute")
        uses_actor_pool = isinstance(compute, ActorPoolStrategy) and isinstance(fn, type)
        if not uses_actor_pool:
            msg = "Rendering the next PDF parent ahead requires an actor stage"
            raise ValueError(msg)
        if "max_concurrency" in kwargs:
            msg = "ray_remote_args cannot override max_concurrency when rendering PDF parents ahead"
            raise ValueError(msg)
        compute.enable_true_multi_threading = True
        if compute.min_size == compute.max_size:
            # A fixed pool needs only the current and next parents. Autoscaling pools retain
            # Ray's higher in-flight limit so they can reach their scale-up threshold.
            compute.max_tasks_in_flight_per_actor = dataset.context.max_tasks_in_flight_per_actor or 2

        class EarlyAdmissionStageActor(fn):
            def __init__(self) -> None:
                super().__init__()
                self._calls = threading.Condition()
                self._arrived = self._served = 0

            def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
                with self._calls:
                    self.stage.queue_renders(batch["item"])
                    turn = self._arrived
                    self._arrived += 1
                    self._calls.wait_for(lambda: self._served == turn)
                try:
                    # The parser, task IDs and metrics belong to one batch at a time.
                    return super().__call__(batch)
                finally:
                    with self._calls:
                        self._served += 1
                        self._calls.notify_all()

        EarlyAdmissionStageActor.__name__ = fn.__name__
        EarlyAdmissionStageActor.__qualname__ = fn.__qualname__
        return super()._map_batches(dataset, EarlyAdmissionStageActor, {**kwargs, "max_concurrency": 2})


class PDFConcurrentRangeAdapter(_PDFRayStageAdapter):
    """Let Ray run several range calls on each HTTP actor. The stage shares one request budget across them."""

    def _map_batches(self, dataset: Dataset, fn: Callable, kwargs: dict[str, Any]) -> Dataset:
        compute = kwargs.get("compute")
        uses_actor_pool = isinstance(compute, ActorPoolStrategy) and isinstance(fn, type)
        if not uses_actor_pool:
            msg = "Concurrent PDF ranges require an actor stage"
            raise ValueError(msg)
        if "max_concurrency" in kwargs:
            msg = "ray_remote_args cannot override max_concurrency when serving concurrent PDF ranges"
            raise ValueError(msg)
        calls = self.stage.concurrent_ranges
        # In-flight tasks alone only queue on the actor. Its calls overlap once they may run on separate threads.
        compute.enable_true_multi_threading = True
        compute.max_tasks_in_flight_per_actor = calls

        class ConcurrentRangeActor(fn):
            def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
                # The timer, task IDs and metrics belong to one call. Copies share the stage's request pool.
                call = BaseStageAdapter(copy.copy(self.stage))
                return {"item": call.process_batch(batch["item"])}

        ConcurrentRangeActor.__name__ = fn.__name__
        ConcurrentRangeActor.__qualname__ = fn.__qualname__
        return super()._map_batches(dataset, ConcurrentRangeActor, {**kwargs, "max_concurrency": calls})


def _prepack_source(source: PDFPartitioningStage, seeds: list[Task]) -> list[Task]:
    # Match the worker's input batches so fan-out results have the same parent task IDs.
    size = 1 if source.batch_size is None else source.batch_size
    if size < 1:
        msg = "batch_size must be positive"
        raise ValueError(msg)
    adapter = BaseStageAdapter(source)
    return [out for start in range(0, len(seeds), size) for out in adapter.process_batch(seeds[start : start + size])]


class PDFPageExecutor(RayDataExecutor):
    """Run page-budget PDF processing and reconcile every output against the selected manifest."""

    def execute(self, stages: list[ProcessingStage], initial_tasks: list[Task] | None = None) -> list[Task]:
        validators = [stage for stage in stages if isinstance(stage, PDFPageBudgetValidationStage)]
        if validators and not all(
            isinstance(stage, PDFPageBudgetValidationStage) for stage in stages[-len(validators) :]
        ):
            msg = "PDF driver validation must follow all distributed stages"
            raise ValueError(msg)
        merges = [stage for stage in stages if isinstance(stage, (PDFDocumentMergeStage, PDFMergeAndWriteStage))]
        page_sources = [
            stage for stage in stages if isinstance(stage, PDFPartitioningStage) and stage.pages_per_task is not None
        ]
        if (
            (page_sources or merges or validators)
            and (array := resolve_slurm_array_config(is_source_stage=True))
            and (array.total_shards != 1 or array.shard_index != array.minimum_shard_index)
        ):
            msg = (
                "Page-budget PDF processing requires a complete document manifest for each run. "
                "Give each array job its own manifest and output directory and set "
                f"{SLURM_ARRAY_ENABLED_ENV_VAR}=0."
            )
            raise ValueError(msg)
        if merges:
            scopes = {scope for stage in validators for scope in (stage.finalizes, stage.finalizes_scope)}
            required = {stage.required_finalizer for stage in merges}
            required.update(
                output_inventory_scope(stage.manifest_path, stage.max_pdfs, stage.file_name_field)
                for stage in page_sources
            )
            if required - scopes:
                msg = "Required final driver validation is missing for the selected PDF manifest"
                raise ValueError(msg)
        for stage in merges:
            merger = stage.merger if isinstance(stage, PDFMergeAndWriteStage) else stage
            if merger.manifest_path is not None:
                spec = stage.ray_stage_spec()
                if stage.num_workers() != 1 or spec.get("is_actor_stage") is not True:
                    msg = "Streaming PDF merge requires one actor"
                    raise ValueError(msg)
                _validate_merge_retries(spec.get("ray_remote_args") or {})
        # These stages refuse every other backend, which cannot keep a document whole or check the manifest.
        admitted = [stage for stage in stages if isinstance(stage, PDFPageExecutionStage)]
        admitted += [stage.merger for stage in stages if isinstance(stage, PDFMergeAndWriteStage)]
        for stage in admitted:
            stage._run_by_page_executor = True
        try:
            return self._run_ray(stages, initial_tasks)
        finally:
            for stage in admitted:
                stage._run_by_page_executor = False

    def _run_ray(self, stages: list[ProcessingStage], initial_tasks: list[Task] | None) -> list[Task]:
        if not stages:
            return []
        if install_ray_data_diagnostics() is DiagnosticsInstallStatus.UNSUPPORTED:
            logger.warning(f"Ray Data scheduler diagnostics are unavailable for Ray {ray.__version__}.")
        register_loguru_serializer()
        context = DataContext.get_current()
        previous_object_support = context.enable_fallback_to_arrow_object_ext_type
        context.enable_fallback_to_arrow_object_ext_type = True
        try:
            env_vars = {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "", **failed_task_runtime_env_vars()}
            ray.init(ignore_reinit_error=True, runtime_env={"env_vars": env_vars})
            return self._execute_stages(stages, initial_tasks or [EmptyTask()])
        finally:
            context.enable_fallback_to_arrow_object_ext_type = previous_object_support
            ray.shutdown()

    def _execute_distributed(self, stages: list[ProcessingStage], tasks: list[Task]) -> list[Task]:
        dataset = self._tasks_to_dataset(tasks)
        execute_setup_on_node(stages, ignore_head_node=self.ignore_head_node)
        for stage in stages:
            dataset = self._stage_adapter(stage).process_dataset(dataset)
        return self._dataset_to_tasks(dataset)

    def _execute_stages(self, stages: list[ProcessingStage], tasks: list[Task]) -> list[Task]:
        last = next(
            (i for i, stage in enumerate(stages) if isinstance(stage, PDFPageBudgetValidationStage)), len(stages)
        )
        distributed = stages[:last]
        if (
            len(distributed) > 1
            and isinstance(distributed[0], PDFPartitioningStage)
            and distributed[0]._prefer_driver_as_source
        ):
            source, *distributed = distributed
            tasks = _prepack_source(source, tasks)

        if distributed and tasks:
            tasks = self._execute_distributed(distributed, tasks)
        elif not distributed and len(tasks) == 1 and isinstance(tasks[0], EmptyTask):
            tasks = []
        # A map or group never receives an empty stream. Missing whole documents must still fail here.
        for validator in stages[last:]:
            tasks = BaseStageAdapter(validator).process_batch(tasks)
        return tasks

    def _stage_adapter(self, stage: ProcessingStage) -> RayDataStageAdapter:
        if isinstance(stage, PDFPartitioningStage) and stage.pages_per_task is not None:
            return _PDFPageSourceAdapter(stage, ignore_head_node=self.ignore_head_node)
        if isinstance(stage, PDFMergeAndWriteStage):
            return _PDFStreamingMergeAdapter(stage, ignore_head_node=self.ignore_head_node)
        if isinstance(stage, PDFDocumentMergeStage):
            adapter = _PDFDocumentGroupAdapter if stage.manifest_path is None else _PDFStreamingMergeAdapter
            return adapter(stage, ignore_head_node=self.ignore_head_node)
        if isinstance(stage, EarlyAdmissionStage) and stage.stream_page_tasks:
            return PDFRenderAheadAdapter(stage, ignore_head_node=self.ignore_head_node)
        if isinstance(stage, NemotronParseHTTPClientStage) and stage.concurrent_ranges > 1:
            return PDFConcurrentRangeAdapter(stage, ignore_head_node=self.ignore_head_node)
        return RayDataStageAdapter(stage, ignore_head_node=self.ignore_head_node)
