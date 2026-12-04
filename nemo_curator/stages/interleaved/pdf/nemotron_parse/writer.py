# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish complete page-budget documents as local Parquet files."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
from fsspec.implementations.local import LocalFileSystem
from fsspec.utils import get_protocol

from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.io.writers.tabular import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import PDFPageExecutionStage, is_sha256_hex
from nemo_curator.stages.interleaved.pdf.nemotron_parse.schema import PAGE_OUTPUT_SCHEMA, align_page_output
from nemo_curator.tasks import FileGroupTask, InterleavedBatch

if TYPE_CHECKING:
    from nemo_curator.backends.base import NodeInfo, WorkerMetadata
    from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage


class PDFPageParquetWriter(InterleavedParquetWriterStage):
    """Publish one document at its versioned output ID, with the shared PDF row schema."""

    def __init__(self, path: str) -> None:
        if get_protocol(path) not in LocalFileSystem.protocol:
            msg = "Page-budget PDF output requires a local filesystem for atomic publication"
            raise ValueError(msg)
        super().__init__(
            path=path,
            mode="error",
            materialize_on_write=False,
            on_materialize_error="warn",
            schema=PAGE_OUTPUT_SCHEMA,
            # pandas dtypes alone do not preserve Arrow field nullability on disk.
            write_kwargs={"engine": "pyarrow", "schema": PAGE_OUTPUT_SCHEMA},
        )

    def _align_output(self, df: pd.DataFrame) -> pd.DataFrame:
        return align_page_output(pa.Table.from_pandas(df, preserve_index=False)).to_pandas(types_mapper=pd.ArrowDtype)

    def process(self, task: InterleavedBatch) -> FileGroupTask:
        output_id = task._metadata.get("output_file_id")
        if not is_sha256_hex(output_id):
            msg = "output_file_id must be a lowercase SHA256 hex digest"
            raise ValueError(msg)
        directory = Path(self._fs_path)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"{output_id}.parquet"
        # Suffix-based readers must never discover an interrupted write.
        temporary = directory / f".{output_id}.{uuid.uuid4().hex}.parquet.partial"
        self.write_data(task, str(temporary))
        temporary.replace(destination)
        return FileGroupTask(
            dataset_name=task.dataset_name,
            data=[str(destination)],
            _metadata={**task._metadata, "format": self.file_extension},
            _stage_perf=task._stage_perf,
        )


@dataclass
class PDFMergeAndWriteStage(PDFPageExecutionStage, ProcessingStage[InterleavedBatch, FileGroupTask]):
    """Write each completed PDF inside the worker holding its page ranges."""

    merger: PDFDocumentMergeStage
    writer: PDFPageParquetWriter
    name = "pdf_merge_and_write"
    is_resumable = False

    def __post_init__(self) -> None:
        if self.merger.manifest_path is None:
            msg = "PDF merge and write requires a manifest-backed merger"
            raise ValueError(msg)
        for stage, workers in ((self.merger, 1), (self.writer, None)):
            if (
                stage.resources != ProcessingStage.resources
                or stage.runtime_env
                or stage.batch_size != 1
                or stage.num_workers_per_node() is not None
                or stage.num_workers() != workers
                or (
                    stage is self.writer and stage.ray_stage_spec() != PDFPageParquetWriter.ray_stage_spec(self.writer)
                )
            ):
                msg = f"{stage.name} has custom worker settings. Run the merger and writer as separate stages."
                raise ValueError(msg)

    @property
    def required_finalizer(self) -> str | tuple[str, str, int | None, str]:
        return self.merger.required_finalizer

    def inputs(self) -> tuple[list[str], list[str]]:
        return self.merger.inputs()

    def outputs(self) -> tuple[list[str], list[str]]:
        return self.writer.outputs()

    def num_workers(self) -> int:
        return 1

    def ray_stage_spec(self) -> dict[str, Any]:
        return self.merger.ray_stage_spec()

    def setup_on_node(self, node_info: NodeInfo | None = None, worker_metadata: WorkerMetadata | None = None) -> None:
        self.merger.setup_on_node(node_info, worker_metadata)
        self.writer.setup_on_node(node_info, worker_metadata)

    def setup(self, worker_metadata: WorkerMetadata | None = None) -> None:
        self.merger.setup(worker_metadata)
        self.writer.setup(worker_metadata)
        self._merge = BaseStageAdapter(self.merger)
        self._write = BaseStageAdapter(self.writer)

    def teardown(self) -> None:
        try:
            self.writer.teardown()
        finally:
            self.merger.teardown()

    def process(self, task: InterleavedBatch) -> list[FileGroupTask]:
        return self.process_batch([task])

    def process_batch(self, tasks: list[InterleavedBatch]) -> list[FileGroupTask]:
        return [file for doc in self._merge.process_batch(tasks) for file in self._write.process_batch([doc])]
