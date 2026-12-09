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

"""Parquet read and write helpers for the interleaved IO stages.

The cuDF functions handle files whose ``source_ref`` carries the Parquet ``FILE``
logical type, which PyArrow can neither write nor open. They need a GPU and a cuDF
build with ``FILE`` support (27.02 or later), and they hold a whole file on the GPU.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any, BinaryIO

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fsspec.core import url_to_fs

if TYPE_CHECKING:
    from collections.abc import Sequence


def read_parquet_with_pyarrow(
    path: str, storage_options: dict[str, Any], columns: Sequence[str] | None = None
) -> pa.Table:
    """Read *path*, or only those of *columns* that the file has."""
    fs, fs_path = url_to_fs(path, **storage_options)
    if columns is not None:
        present = set(pq.read_schema(fs_path, filesystem=fs).names)
        columns = [name for name in columns if name in present]
    return pq.read_table(fs_path, columns=columns, filesystem=fs)


def read_parquet_with_cudf(
    path: str, storage_options: dict[str, Any], columns: Sequence[str] | None = None
) -> pa.Table:
    """Read *path*, or only those of *columns* that the file has, through cuDF."""
    import cudf

    # cuDF gets the bytes, not the path: given a path it inspects the file with PyArrow first (NVIDIA/cudf#25818).
    fs, fs_path = url_to_fs(path, **storage_options)
    raw = io.BytesIO(fs.cat_file(fs_path))
    # cuDF skips the names the file lacks.
    table = cudf.read_parquet(raw, columns=None if columns is None else list(columns)).to_arrow(preserve_index=False)
    return table.replace_schema_metadata()


def _binary_as_string(dtype: pa.DataType) -> pa.DataType:
    if pa.types.is_binary(dtype):
        return pa.string()
    if pa.types.is_large_binary(dtype):
        return pa.large_string()
    if pa.types.is_struct(dtype):
        return pa.struct([f.with_type(_binary_as_string(f.type)) for f in dtype])
    return dtype


def _binary_column_paths(schema: pa.Schema) -> set[str]:
    """Names of the binary columns of *schema*, a struct child as ``parent.child`` the way cuDF names it."""
    flat = schema.empty_table()
    while any(pa.types.is_struct(f.type) for f in flat.schema):
        flat = flat.flatten()
    return {f.name for f in flat.schema if pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type)}


def write_parquet_with_cudf(table: pa.Table, fobj: BinaryIO, **write_kwargs: Any) -> None:  # noqa: ANN401
    """Write *table* with ``source_ref`` annotated as ``FILE``; *write_kwargs* go to ``cudf.DataFrame.to_parquet``."""
    import cudf

    # cuDF writes a null list row that spans child values, as a cast from a fixed-size list leaves it, as a
    # non-null list (NVIDIA/cudf#25819): take() rebuilds such rows empty in the columns that hold a list.
    rows = pa.array(range(table.num_rows), pa.int64())
    # cuDF has no binary type (NVIDIA/cudf#23492): bytes go in as strings and the named columns are written as binary.
    columns = [
        pc.cast(
            col.take(rows) if "list<" in str(col.type) else col,
            options=pc.CastOptions(target_type=_binary_as_string(col.type), allow_invalid_utf8=True),
        )
        for col in table.columns
    ]
    write_kwargs.setdefault("row_group_size_rows", 128_000)
    cudf.DataFrame.from_arrow(pa.table(columns, names=table.column_names)).to_parquet(
        fobj,
        index=False,
        file_columns={"source_ref"} if "source_ref" in table.column_names else None,
        output_as_binary=_binary_column_paths(table.schema),
        **write_kwargs,
    )
