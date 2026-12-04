# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ray Data execution for page-budget PDF readers and their Parquet inventory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.backends.ray_data.adapter import RayDataStageAdapter
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse._early_admission import EarlyAdmissionStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import output_inventory_scope
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import PDFPageBudgetValidationStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFMergeAndWriteStage, PDFPageParquetWriter
from nemo_curator.tasks import EmptyTask

if TYPE_CHECKING:
    from collections.abc import Callable

    from ray.data import Dataset

    from nemo_curator.tasks import Task


def _add_document_key(batch: dict[str, Any]) -> dict[str, Any]:
    keys = [task._metadata.get("pdf_document_id") for task in batch["item"]]
    if any(not isinstance(value, str) or not value for value in keys):
        msg = "Every PDF range must have a nonempty pdf_document_id"
        raise ValueError(msg)
    return {"item": batch["item"], "pdf_document_id": keys}


class _PDFDocumentGroupAdapter(RayDataStageAdapter):
    def _map_batches(self, dataset: Dataset, fn: Callable, kwargs: dict[str, Any]) -> Dataset:
        keyed = dataset.map_batches(_add_document_key, batch_format="numpy")
        return keyed.groupby("pdf_document_id").map_groups(fn, batch_format="numpy", **kwargs)


class _PDFPublicationAdapter(RayDataStageAdapter):
    def _map_batches(self, dataset: Dataset, fn: Callable, kwargs: dict[str, Any]) -> Dataset:
        class PDFMergeAndWriteActor(fn):
            def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
                # The two component adapters each assign their task IDs and record their performance.
                return {"item": self.stage.process_batch(batch["item"])}

        return super()._map_batches(dataset, PDFMergeAndWriteActor, kwargs)


def _prepack_source(source: PDFPartitioningStage, seeds: list[Task]) -> list[Task]:
    # Match the worker's input batches so fan-out results have the same parent task IDs.
    size = 1 if source.batch_size is None else source.batch_size
    if size < 1:
        msg = "batch_size must be positive"
        raise ValueError(msg)
    adapter = BaseStageAdapter(source)
    return [out for start in range(0, len(seeds), size) for out in adapter.process_batch(seeds[start : start + size])]


def _can_publish_in_merge_actor(merger: PDFDocumentMergeStage, writer: ProcessingStage) -> bool:
    if (
        type(merger) is not PDFDocumentMergeStage
        or merger.manifest_path is None
        or type(writer) is not PDFPageParquetWriter
    ):
        return False
    return all(
        not stage.runtime_env
        and stage.batch_size == 1
        and stage.resources == ProcessingStage.resources
        and stage.num_workers() == type(stage).num_workers(stage)
        and stage.num_workers_per_node() is None
        and stage.ray_stage_spec() == type(stage).ray_stage_spec(stage)
        for stage in (merger, writer)
    )


def _combine_publication(stages: list[ProcessingStage]) -> list[ProcessingStage]:
    result = []
    for stage in stages:
        if result and isinstance(result[-1], PDFDocumentMergeStage) and _can_publish_in_merge_actor(result[-1], stage):
            result[-1] = PDFMergeAndWriteStage(result[-1], stage)
        else:
            result.append(stage)
    return result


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
        if merges:
            scopes = {scope for stage in validators for scope in (stage.finalizes, stage.finalizes_scope)}
            required = {stage.required_finalizer for stage in merges}
            required.update(
                output_inventory_scope(stage.manifest_path, stage.max_pdfs, stage.file_name_field)
                for stage in stages
                if isinstance(stage, PDFPartitioningStage) and stage.pages_per_task is not None
            )
            if required - scopes:
                msg = "Required final driver validation is missing for the selected PDF manifest"
                raise ValueError(msg)
        for stage in merges:
            merger = stage.merger if isinstance(stage, PDFMergeAndWriteStage) else stage
            if merger.manifest_path is not None:
                spec = stage.ray_stage_spec()
                remote = spec.get("ray_remote_args") or {}
                if (
                    stage.num_workers() != 1
                    or spec.get("is_actor_stage") is not True
                    or any(remote.get(key) != 0 for key in ("max_restarts", "max_task_retries"))
                ):
                    msg = "Streaming PDF merge requires one actor with max_restarts=0 and max_task_retries=0"
                    raise ValueError(msg)
        return super().execute(stages, initial_tasks)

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
            tasks = super()._execute_stages(_combine_publication(distributed), tasks)
        elif not distributed and len(tasks) == 1 and isinstance(tasks[0], EmptyTask):
            tasks = []
        # A map or group never receives an empty stream. Missing whole documents must still fail here.
        for validator in stages[last:]:
            tasks = BaseStageAdapter(validator).process_batch(tasks)
        return tasks

    def _stage_adapter(self, stage: ProcessingStage) -> RayDataStageAdapter:
        if isinstance(stage, PDFMergeAndWriteStage):
            return _PDFPublicationAdapter(stage, ignore_head_node=self.ignore_head_node)
        if isinstance(stage, PDFDocumentMergeStage) and stage.manifest_path is None:
            return _PDFDocumentGroupAdapter(stage, ignore_head_node=self.ignore_head_node)
        if isinstance(stage, EarlyAdmissionStage) and stage.stream_page_tasks:
            from nemo_curator.stages.interleaved.pdf.nemotron_parse._render_ahead import PDFRenderAheadAdapter

            return PDFRenderAheadAdapter(stage, ignore_head_node=self.ignore_head_node)
        return super()._stage_adapter(stage)
