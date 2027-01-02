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

from collections.abc import Iterator
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fsspec.core import split_protocol
from loguru import logger

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.deduplication.id_generator import CURATOR_DEDUP_ID_STR
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import FileGroupTask
from nemo_curator.utils.file_utils import create_or_overwrite_dir, get_fs

_STREAM_BATCH_ROWS = 131_072
_FLUSH_EDGE_THRESHOLD = 1_000_000


def _is_list_like(data_type: pa.DataType) -> bool:
    return pa.types.is_list(data_type) or pa.types.is_large_list(data_type) or pa.types.is_fixed_size_list(data_type)


def _expand_var_list_edges(arr: pa.Array) -> tuple[pa.Array, pa.Array]:
    val_type = arr.type.value_type
    n = len(arr)
    if n == 0:
        empty = pa.array([], type=val_type)
        return empty, empty

    offsets = arr.offsets.to_numpy(zero_copy_only=False)
    start = int(offsets[0])
    end = int(offsets[-1])
    span = end - start
    if span <= 1:
        empty = pa.array([], type=val_type)
        return empty, empty

    sliced_values = arr.values.slice(start, span)
    if n == 1:
        return sliced_values.slice(0, span - 1), sliced_values.slice(1, span - 1)

    mask = np.ones(span - 1, dtype=np.uint8)
    inner_ends = offsets[1:-1]
    if start < offsets[1] and offsets[-2] < end:
        mask[inner_ends - (start + 1)] = 0
    else:
        valid_ends = inner_ends[(inner_ends > start) & (inner_ends < end)] - (start + 1)
        if valid_ends.size:
            mask[valid_ends] = 0

    idx = np.flatnonzero(mask)
    if idx.size == 0:
        empty = pa.array([], type=val_type)
        return empty, empty

    idx_arr = pa.array(idx)
    return sliced_values.take(idx_arr), sliced_values.slice(1).take(idx_arr)


def _expand_fixed_list_edges(arr: pa.Array) -> tuple[pa.Array, pa.Array]:
    k = arr.type.list_size
    val_type = arr.type.value_type
    if k <= 1 or len(arr) == 0:
        empty = pa.array([], type=val_type)
        return empty, empty

    start = arr.offset * k
    span = len(arr) * k
    mask = np.ones(span - 1, dtype=np.uint8)
    mask[k - 1 :: k] = 0
    idx_arr = pa.array(np.flatnonzero(mask))
    sliced_values = arr.values.slice(start, span)
    return sliced_values.take(idx_arr), sliced_values.slice(1).take(idx_arr)


def _expand_bucket_list_edges(arr: pa.Array) -> tuple[pa.Array, pa.Array]:
    """Expand adjacent document pairs within each bucket directly on Arrow buffers."""
    arr_type = arr.type
    if pa.types.is_list(arr_type) or pa.types.is_large_list(arr_type):
        return _expand_var_list_edges(arr)
    if pa.types.is_fixed_size_list(arr_type):
        return _expand_fixed_list_edges(arr)
    empty = pa.array([], type=arr_type)
    return empty, empty


def _flush_packed_buckets(sub_offsets: list[int], chunk_x: list[pa.Array]) -> tuple[pa.Array, pa.Array] | None:
    packed = pa.ListArray.from_arrays(pa.array(sub_offsets, type=pa.int64()), pa.concat_arrays(chunk_x))
    x_arr, y_arr = _expand_var_list_edges(packed)
    return (x_arr, y_arr) if len(x_arr) else None


def _slice_single_bucket_edges(
    bucket_vals: pa.Array,
    n_edges: int,
    max_edges: int,
) -> Iterator[tuple[pa.Array, pa.Array]]:
    for pos in range(0, n_edges, max_edges):
        step = min(max_edges, n_edges - pos)
        yield bucket_vals.slice(pos, step), bucket_vals.slice(pos + 1, step)


def _iter_var_list_edges_chunked(arr: pa.Array, max_edges: int) -> Iterator[tuple[pa.Array, pa.Array]]:
    offsets = arr.offsets.to_numpy(zero_copy_only=False)
    sub_offsets: list[int] = [0]
    chunk_x: list[pa.Array] = []
    chunk_edges = 0

    for i in range(len(arr)):
        b_start = int(offsets[i])
        b_len = int(offsets[i + 1]) - b_start
        if b_len <= 1:
            continue

        n_edges = b_len - 1
        if n_edges > max_edges:
            if chunk_edges and (flushed := _flush_packed_buckets(sub_offsets, chunk_x)) is not None:
                yield flushed
            chunk_x.clear()
            chunk_edges = 0
            sub_offsets = [0]
            yield from _slice_single_bucket_edges(arr.values.slice(b_start, b_len), n_edges, max_edges)
            continue

        sub_offsets.append(sub_offsets[-1] + b_len)
        chunk_x.append(arr.values.slice(b_start, b_len - 1))
        chunk_edges += n_edges
        if chunk_edges >= max_edges:
            if (flushed := _flush_packed_buckets(sub_offsets, chunk_x)) is not None:
                yield flushed
            chunk_x.clear()
            chunk_edges = 0
            sub_offsets = [0]

    if chunk_edges and (flushed := _flush_packed_buckets(sub_offsets, chunk_x)) is not None:
        yield flushed


def _expand_bucket_pairs_bounded(
    arr: pa.Array,
    max_edges: int,
) -> Iterator[tuple[pa.Array, pa.Array]]:
    """Yield edge pairs for an Arrow list array, chunking oversized single buckets."""
    if not (pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type)) or len(arr) == 0:
        x_arr, y_arr = _expand_bucket_list_edges(arr)
        if len(x_arr):
            yield x_arr, y_arr
        return

    offsets = arr.offsets.to_numpy(zero_copy_only=False)
    if int(np.max(offsets[1:] - offsets[:-1])) <= max_edges:
        x_arr, y_arr = _expand_bucket_list_edges(arr)
        if len(x_arr):
            yield x_arr, y_arr
        return

    yield from _iter_var_list_edges_chunked(arr, max_edges)


class BucketsToEdgesStage(ProcessingStage[FileGroupTask, FileGroupTask]):
    """
    Stage that takes in a file consiting of LSH bucket ids and document ids belonging to the bucket
    and outputs a file consisting of edges between documents with the same bucket id.

    Args:
        document_id_field: The field name containing the document ids for each bucket.
        output_path: The directory to write the output file to.
        read_kwargs: Keyword arguments to pass for reading the input files.
            Only the storage_options key is supported for now.
        write_kwargs: Keyword arguments to pass for writing the output files.
            Only the storage_options key is supported for now.
    """

    name = "BucketsToEdgesStage"
    resources = Resources(cpus=1.0)

    def __init__(
        self,
        output_path: str,
        document_id_field: str = CURATOR_DEDUP_ID_STR,
        read_kwargs: dict[str, Any] | None = None,
        write_kwargs: dict[str, Any] | None = None,
    ):
        self.document_id_field = document_id_field
        self._check_io_kwargs(read_kwargs)
        self._check_io_kwargs(write_kwargs)
        self.read_storage_options = read_kwargs.get("storage_options") if read_kwargs is not None else None
        self.write_storage_options = write_kwargs.get("storage_options") if write_kwargs is not None else None

        self.output_fs = get_fs(output_path, self.write_storage_options)
        self.output_path = self.output_fs.sep.join([output_path, self.name])

        # Handle output directory cleanup logic
        create_or_overwrite_dir(self.output_path, fs=self.output_fs)

    def _check_io_kwargs(self, kwargs: dict[str, Any] | None) -> None:
        if kwargs is not None:
            unused_keys = set(kwargs.keys()) - {"storage_options"}
            if len(unused_keys) > 0:
                logger.warning(f"{unused_keys} will be ignored as this stage only supports 'storage_options'.")

    def _resolve_input_schema(self, paths: list[str]) -> tuple[dict[str, Any], pa.Schema]:
        """Read Parquet footers with short-lived readers and resolve a unified edge value type."""
        fs_by_protocol: dict[str, Any] = {}
        val_types: list[pa.DataType] = []

        for path in paths:
            protocol, _ = split_protocol(path)
            input_fs = fs_by_protocol.get(protocol)
            if input_fs is None:
                input_fs = get_fs(path, self.read_storage_options)
                fs_by_protocol[protocol] = input_fs
            file_schema = pq.read_schema(path, filesystem=input_fs)
            field_type = file_schema.field(self.document_id_field).type
            if _is_list_like(field_type):
                val_type = field_type.value_type
                if not pa.types.is_null(val_type) and val_type not in val_types:
                    val_types.append(val_type)

        if not val_types:
            value_type = pa.null()
        elif len(val_types) == 1:
            value_type = val_types[0]
        else:
            unified = pa.unify_schemas(
                [pa.schema([("v", t)]) for t in val_types],
                promote_options="permissive",
            )
            value_type = unified.field("v").type

        x_col = f"{self.document_id_field}_x"
        y_col = f"{self.document_id_field}_y"
        return fs_by_protocol, pa.schema([(x_col, value_type), (y_col, value_type)])

    def _iter_expanded_edge_batches(
        self,
        paths: list[str],
        fs_by_protocol: dict[str, Any],
        schema: pa.Schema,
    ) -> Iterator[pa.RecordBatch]:
        value_type = schema.field(0).type
        pending_x: list[pa.Array] = []
        pending_y: list[pa.Array] = []
        pending_edges = 0

        def make_batch() -> pa.RecordBatch:
            x_col = pending_x[0] if len(pending_x) == 1 else pa.concat_arrays(pending_x)
            y_col = pending_y[0] if len(pending_y) == 1 else pa.concat_arrays(pending_y)
            return pa.RecordBatch.from_arrays([x_col, y_col], schema=schema)

        for path in paths:
            protocol, _ = split_protocol(path)
            input_fs = fs_by_protocol[protocol]
            with pq.ParquetFile(path, filesystem=input_fs) as parquet_file:
                for record_batch in parquet_file.iter_batches(
                    columns=[self.document_id_field],
                    batch_size=_STREAM_BATCH_ROWS,
                ):
                    for raw_x, raw_y in _expand_bucket_pairs_bounded(record_batch.column(0), _FLUSH_EDGE_THRESHOLD):
                        if len(raw_x) == 0:
                            continue
                        x_arr = raw_x.cast(value_type) if raw_x.type != value_type else raw_x
                        y_arr = raw_y.cast(value_type) if raw_y.type != value_type else raw_y
                        if pending_edges and pending_edges + len(x_arr) > _FLUSH_EDGE_THRESHOLD:
                            yield make_batch()
                            pending_x.clear()
                            pending_y.clear()
                            pending_edges = 0
                        pending_x.append(x_arr)
                        pending_y.append(y_arr)
                        pending_edges += len(x_arr)
                        if pending_edges >= _FLUSH_EDGE_THRESHOLD:
                            yield make_batch()
                            pending_x.clear()
                            pending_y.clear()
                            pending_edges = 0

        if pending_edges:
            yield make_batch()

    def _write_edge_batches(
        self,
        paths: list[str],
        fs_by_protocol: dict[str, Any],
        output_path: str,
        schema: pa.Schema,
    ) -> int:
        total_edges = 0
        writer: pq.ParquetWriter | None = None
        try:
            for batch in self._iter_expanded_edge_batches(paths, fs_by_protocol, schema):
                if writer is None:
                    writer = pq.ParquetWriter(output_path, schema, filesystem=self.output_fs)
                writer.write_batch(batch)
                total_edges += batch.num_rows
        finally:
            if writer is not None:
                writer.close()

        if total_edges == 0:
            value_type = schema.field(0).type
            empty_table = pa.Table.from_arrays(
                [pa.array([], type=value_type), pa.array([], type=value_type)], schema=schema
            )
            pq.write_table(empty_table, output_path, filesystem=self.output_fs)
        return total_edges

    def process(self, task: FileGroupTask) -> FileGroupTask:
        fs_by_protocol, schema = self._resolve_input_schema(task.data)

        output_path = self.output_fs.sep.join([self.output_path, f"{task.task_id}.parquet"])
        total_edges = self._write_edge_batches(task.data, fs_by_protocol, output_path, schema)

        return FileGroupTask(
            dataset_name=f"{task.dataset_name}_edges",
            data=[output_path],
            _metadata={
                **task._metadata,
                "storage_options": self.write_storage_options,
                "task_weight": total_edges,
            },
            _stage_perf=task._stage_perf,
        )
