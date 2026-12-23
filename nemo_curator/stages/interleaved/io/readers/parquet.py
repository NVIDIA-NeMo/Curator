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

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pyarrow as pa

from nemo_curator.core.utils import split_table_by_group
from nemo_curator.stages.interleaved.utils import resolve_storage_options
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import FileGroupTask, InterleavedBatch
from nemo_curator.tasks.interleaved import INTERLEAVED_SCHEMA
from nemo_curator.utils.parquet_utils import read_parquet_with_cudf, read_parquet_with_pyarrow

from .base import BaseInterleavedReader


@dataclass
class InterleavedParquetReaderStage(BaseInterleavedReader):
    """Read interleaved Parquet files into an ``InterleavedBatch``.

    *fields* lists extra (passthrough) column names to read beyond the reserved
    schema columns.  Any *fields* entry that is absent from a given file is
    null-filled, consistent with how the WebDataset reader handles ``fields``.
    Reserved columns are always read regardless of *fields*.

    When *max_batch_bytes* is set, the combined table is split into multiple
    batches so that no single batch exceeds the byte limit.  Each split's
    ``source_files`` metadata lists only the parquet files that contributed
    rows to that batch.

    Files whose ``source_ref`` carries the Parquet ``FILE`` logical type, as
    ``InterleavedParquetWriterStage(file_logical_type=True)`` writes them, are read
    like any other file.

    *backend* picks the engine: ``"pyarrow"`` (the default) reads on the CPU,
    ``"cudf"`` on a GPU. With cuDF each file has to fit in GPU memory, and
    passthrough columns come back with cuDF's types: fixed-size lists as lists,
    binary as strings. Pass a *schema* that lists every column to keep to get them
    back as written (*schema_overrides* keeps only the reserved columns and the
    ones it names). cuDF cannot read ``float16`` columns: the stage raises unless
    *fields* leaves them out.
    """

    fields: tuple[str, ...] | None = None
    max_batch_bytes: int | None = None
    backend: Literal["pyarrow", "cudf"] = "pyarrow"
    name: str = "interleaved_parquet_reader"

    def __post_init__(self) -> None:
        super().__post_init__()
        self._storage_options = resolve_storage_options(io_kwargs=self.read_kwargs)
        if self.backend == "cudf":
            self.resources = Resources(cpus=1.0, gpus=1.0)
        elif self.backend != "pyarrow":
            msg = f"backend must be 'pyarrow' or 'cudf', got {self.backend!r}"
            raise ValueError(msg)

    def _null_fill_missing_columns(self, table: pa.Table) -> pa.Table:
        """Null-fill any reserved or extra *fields* columns absent from *table*.

        Handles both reserved columns (typed from INTERLEAVED_SCHEMA) and user-requested
        passthrough fields (pa.null() typed, resolved later by _align_output).
        A single set() pass avoids duplicate schema introspection.
        """
        existing = set(table.schema.names)
        for schema_field in INTERLEAVED_SCHEMA:
            if schema_field.name not in existing:
                table = table.append_column(schema_field, pa.nulls(len(table), type=schema_field.type))
                existing.add(schema_field.name)
        if self.fields:
            for f in self.fields:
                if f not in existing:
                    table = table.append_column(pa.field(f, pa.null()), pa.nulls(len(table), type=pa.null()))
        return table

    def process(self, task: FileGroupTask) -> InterleavedBatch | list[InterleavedBatch]:
        tables: list[pa.Table] = []
        sample_id_to_path: dict[str, str] = {}

        # Reserved columns in schema order, then *fields*; names a file lacks are null-filled after the read.
        columns = None if self.fields is None else list(dict.fromkeys([*INTERLEAVED_SCHEMA.names, *self.fields]))
        read_parquet = read_parquet_with_cudf if self.backend == "cudf" else read_parquet_with_pyarrow
        for path in task.data:
            table = read_parquet(path, self._storage_options, columns)
            for sid in table["sample_id"].unique().to_pylist():
                sample_id_to_path.setdefault(sid, path)
            # Per file, so that a task can mix files with the old JSON source_ref and the FILE struct.
            # Through the requested schema, so that a type override applies before any cast to the default type.
            tables.append(self._align_output(table))

        if tables:
            # Permissive: the same column is string in one file and large_string in the next, by who wrote it.
            combined = pa.concat_tables(tables, promote_options="permissive")
            combined = self._null_fill_missing_columns(combined)
            combined = self._align_output(combined)
        else:
            base = self.schema if self.schema is not None else INTERLEAVED_SCHEMA
            combined = pa.Table.from_pylist([], schema=base)

        splits = split_table_by_group(combined, "sample_id", max_batch_bytes=self.max_batch_bytes)
        batches: list[InterleavedBatch] = []
        for idx, split in enumerate(splits):
            metadata: dict[str, Any] = dict(task._metadata)
            if len(splits) == 1:
                metadata["source_files"] = list(task.data)
            else:
                metadata["source_files"] = self._source_files_for_split(split, idx, sample_id_to_path, task.data)
            if self._storage_options:
                metadata["source_storage_options"] = self._storage_options
            batches.append(
                InterleavedBatch(
                    dataset_name=task.dataset_name,
                    data=split,
                    _metadata=metadata,
                    _stage_perf=task._stage_perf,
                )
            )
        return batches if len(batches) > 1 else batches[0]
