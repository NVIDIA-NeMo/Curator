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
from typing import TYPE_CHECKING, Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq

from nemo_curator.stages.resources import Resources
from nemo_curator.utils.parquet_utils import (
    PYARROW_LT_25,
    empty_null_list_rows,
    mark_file_columns,
    write_parquet_with_cudf,
)

from .base import BaseInterleavedWriter

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class InterleavedParquetWriterStage(BaseInterleavedWriter):
    """Write interleaved rows to Parquet with optional binary materialization.

    ``source_ref`` is written as a plain group with the fields of the Parquet ``FILE``
    logical type. ``file_logical_type=True`` also marks the column as ``FILE`` in the
    file footer; PyArrow up to 26, and so pandas, cannot open such a file, while
    ``InterleavedParquetReaderStage`` can.

    *backend* picks the engine. ``"pyarrow"`` (the default) writes on the CPU and
    passes ``write_kwargs`` to ``pyarrow.parquet.write_table``. ``"cudf"`` writes on
    a GPU and passes them to ``cudf.DataFrame.to_parquet``: each batch has to fit in
    GPU memory, and the ``FILE`` mark needs cuDF 27.02 or later. cuDF takes no
    ``float16`` or ``list<binary>`` column. cuDF writes a ``fixed_size_list`` column
    as a list, and so does PyArrow before 25 when the column has null rows.
    """

    file_extension: str = "parquet"
    name: str = "interleaved_parquet_writer"
    file_logical_type: bool = False
    backend: Literal["pyarrow", "cudf"] = "pyarrow"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.backend == "cudf":
            self.resources = Resources(cpus=1.0, gpus=1.0)
        elif self.backend != "pyarrow":
            msg = f"backend must be 'pyarrow' or 'cudf', got {self.backend!r}"
            raise ValueError(msg)

    def _write_dataframe(self, df: pd.DataFrame, file_path: str, write_kwargs: dict[str, Any]) -> None:
        options = {"compression": "snappy"} | write_kwargs
        options.pop("index", None)  # the base writer sets it for pandas
        # No pandas metadata: pandas cannot read back what it writes there for a struct column.
        table = pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata()
        mark = self.file_logical_type and "source_ref" in table.column_names
        with self._time_metric("parquet_write_s"), self.fs.open(file_path, "wb") as fobj:
            if self.backend == "cudf":
                write_parquet_with_cudf(table, fobj, file_columns={"source_ref"} if mark else None, **options)
                return
            options.setdefault("row_group_size", 128_000)
            if PYARROW_LT_25:
                table = empty_null_list_rows(table)
            if mark:
                # shortcut: the file is built in memory to mark its footer, write the tail apart if files outgrow memory
                buffer = pa.BufferOutputStream()
                pq.write_table(table, buffer, **options)
                data = memoryview(mark_file_columns(buffer.getvalue(), ("source_ref",)))
                for start in range(0, len(data), 16 << 20):  # s3fs copies one huge write twice
                    fobj.write(data[start : start + (16 << 20)])
            else:
                pq.write_table(table, fobj, **options)
