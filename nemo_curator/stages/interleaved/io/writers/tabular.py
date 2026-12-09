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
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nemo_curator.stages.resources import Resources

from .base import BaseInterleavedWriter

_DICTIONARY_COLUMNS = [
    "position",
    "modality",
    "content_type",
    "source_ref.uri",
    "source_ref.content_type",
    "source_frame_index",
]


def _binary_as_string(dtype: pa.DataType) -> pa.DataType:
    if pa.types.is_binary(dtype):
        return pa.string()
    if pa.types.is_large_binary(dtype):
        return pa.large_string()
    if pa.types.is_struct(dtype):
        return pa.struct([f.with_type(_binary_as_string(f.type)) for f in dtype])
    return dtype


@dataclass
class InterleavedParquetWriterStage(BaseInterleavedWriter):
    """Write interleaved rows to Parquet with optional binary materialization.

    With ``file_logical_type=True`` the file is written by cuDF, which annotates
    ``source_ref`` with the Parquet ``FILE`` logical type. The stage then needs a
    GPU and a cuDF build with ``FILE`` writer support (27.02 or later), and
    ``write_kwargs`` are passed to ``cudf.DataFrame.to_parquet``. PyArrow cannot
    write the annotation, so the default path leaves ``source_ref`` a plain group
    with the same fields.
    """

    file_extension: str = "parquet"
    name: str = "interleaved_parquet_writer"
    file_logical_type: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.file_logical_type:
            self.resources = Resources(cpus=1.0, gpus=1.0)

    def _write_table(self, table: pa.Table, file_path: str, write_kwargs: dict[str, Any]) -> None:
        write_kwargs.setdefault("compression", "snappy")
        write_kwargs.pop("index", None)
        table = table.replace_schema_metadata()
        with self.fs.open(file_path, "wb") as fobj, self._time_metric("parquet_write_s"):
            if self.file_logical_type:
                self._write_with_cudf(table, fobj, write_kwargs)
            else:
                write_kwargs.setdefault("row_group_size", 128_000)
                write_kwargs.setdefault("use_dictionary", _DICTIONARY_COLUMNS)
                pq.write_table(table, fobj, **write_kwargs)

    @staticmethod
    def _write_with_cudf(table: pa.Table, fobj: Any, write_kwargs: dict[str, Any]) -> None:  # noqa: ANN401
        import cudf

        # cuDF has no binary type (NVIDIA/cudf#23492): bytes go in as strings and the named columns are written as binary.
        binary_columns = {
            f.name for f in table.schema if pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type)
        }
        # cuDF writes a null list row that spans child values, as a cast from a fixed-size list leaves it, as a
        # non-null list (NVIDIA/cudf#25819): take() rebuilds such rows empty in the columns that hold a list.
        rows = pa.array(range(table.num_rows))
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
            output_as_binary=binary_columns,
            **write_kwargs,
        )
