# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish complete page-budget documents as local Parquet files."""

from __future__ import annotations

import uuid
from pathlib import Path

import pandas as pd
import pyarrow as pa
from fsspec.implementations.local import LocalFileSystem
from fsspec.utils import get_protocol

from nemo_curator.stages.interleaved.io.writers.tabular import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import is_sha256_hex
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import PAGE_OUTPUT_SCHEMA, align_page_output
from nemo_curator.tasks import FileGroupTask, InterleavedBatch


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
