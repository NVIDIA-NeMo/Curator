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
import pyarrow.parquet as pq

from nemo_curator.stages.interleaved.utils.parquet_utils import write_parquet_with_cudf
from nemo_curator.stages.resources import Resources

from .base import BaseInterleavedWriter


@dataclass
class InterleavedParquetWriterStage(BaseInterleavedWriter):
    """Write interleaved rows to Parquet with optional binary materialization.

    With ``file_logical_type=True`` the file is written by cuDF, which annotates
    ``source_ref`` with the Parquet ``FILE`` logical type. The stage then needs a
    GPU and a cuDF build with ``FILE`` writer support (27.02 or later), each batch
    has to fit in GPU memory, and ``write_kwargs`` are passed to
    ``cudf.DataFrame.to_parquet``. PyArrow cannot write the annotation, so the
    default path leaves ``source_ref`` a plain group with the same fields and
    passes ``write_kwargs`` to ``pyarrow.parquet.write_table``.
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
        table = table.replace_schema_metadata()
        with self.fs.open(file_path, "wb") as fobj, self._time_metric("parquet_write_s"):
            if self.file_logical_type:
                write_parquet_with_cudf(table, fobj, **write_kwargs)
            else:
                write_kwargs.setdefault("row_group_size", 128_000)
                pq.write_table(table, fobj, **write_kwargs)
