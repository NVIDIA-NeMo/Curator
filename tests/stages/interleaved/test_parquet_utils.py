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

from io import BytesIO
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.stages.interleaved.utils.parquet_utils import (
    _binary_column_paths,
    _file_mark,
    _has_float16,
    _skip,
    empty_null_list_rows,
    mark_file_columns,
    open_parquet_file,
    read_parquet_with_pyarrow,
)
from nemo_curator.tasks.interleaved import INTERLEAVED_SCHEMA

from .conftest import file_reference_table


def test_binary_column_paths_name_struct_children() -> None:
    """cuDF looks a nested column up by its dotted path; ``source_ref.inline`` is one of them."""
    nested = pa.struct(
        [("thumb", pa.large_binary()), ("alt", pa.string()), ("raw", pa.struct([("data", pa.binary())]))]
    )
    schema = INTERLEAVED_SCHEMA.append(pa.field("img", nested)).append(pa.field("url", pa.string()))
    assert _binary_column_paths(schema) == {"binary_content", "source_ref.inline", "img.thumb", "img.raw.data"}


def test_has_float16_looks_inside_nested_types() -> None:
    assert _has_float16(pa.list_(pa.float16(), 4))
    assert _has_float16(pa.struct([("a", pa.list_(pa.struct([("b", pa.float16())])))]))
    assert not _has_float16(pa.struct([("halffloat", pa.list_(pa.float32()))]))


def test_empty_null_list_rows() -> None:
    """Null rows of a list span no child values afterwards, which old PyArrow and cuDF need to write them."""
    fixed = pa.array([[1.0, 2.0], None, [3.0, 4.0], None], pa.list_(pa.float32(), 2))
    table = pa.table({"fixed": fixed, "cast": fixed.cast(pa.list_(pa.float32())), "n": [1, 2, 3, 4]})
    clean = empty_null_list_rows(table)
    assert clean.to_pylist() == table.to_pylist()
    assert clean.schema.types == [pa.list_(pa.float32()), pa.list_(pa.float32()), pa.int64()]
    for name in ("fixed", "cast"):
        assert clean[name].combine_chunks().offsets.to_pylist() == [0, 2, 2, 4, 4]
    # Without null rows there is nothing to rebuild: the column keeps its fixed size, as main wrote it.
    full = pa.table({"fixed": fixed.drop_null()})
    assert empty_null_list_rows(full).equals(full)


def test_mark_file_columns_changes_only_the_footer() -> None:
    """The FILE mark is five footer bytes on a top-level group, and ``open_parquet_file`` reads past it."""
    table = file_reference_table().drop_columns("vec")  # PyArrow before 25 cannot write its null rows
    # A LIST group right before the FILE group and a leaf with a logical type: neither may be touched.
    table = table.add_column(table.column_names.index("source_ref"), "tags", pa.array([["a"], None, [], ["b"]]))
    table = table.append_column("seen", pa.array([1, 2, 3, None], pa.timestamp("ns")))
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, row_group_size=2)
    plain = sink.getvalue().to_pybytes()
    footer_start = len(plain) - 8 - int.from_bytes(plain[-8:-4], "little")

    marked = mark_file_columns(plain, ("source_ref",))
    assert len(marked) == len(plain) + 5
    assert marked[:footer_start] == plain[:footer_start]
    # name, num_children=6, logicalType=FILE: the bytes cuDF writes for the group
    assert b"\x18\x0asource_ref\x15\x0c\x5c\x0c\x26\x00\x00\x00" in marked[footer_start:]
    assert open_parquet_file(BytesIO(marked)).read().equals(table)
    assert open_parquet_file(BytesIO(plain)).read().equals(table)

    broken = plain[:footer_start] + b"\xff" * (len(plain) - 8 - footer_start) + plain[-8:]
    with pytest.raises(OSError, match="thrift"):  # PyArrow's own error, not one from the footer walk
        open_parquet_file(BytesIO(broken))

    # A field PyArrow skips (id 100, a list that claims 2**40 one-byte items): the walk stops after the schema
    # and never counts them, and inside the schema it refuses such a count.
    huge_list = b"\xf1" + b"\x80" * 5 + b"\x20"
    footer = marked[footer_start:-9] + b"\x09\xc8\x01" + huge_list + b"\x00"
    extended = marked[:footer_start] + footer + len(footer).to_bytes(4, "little") + b"PAR1"
    assert open_parquet_file(BytesIO(extended)).read().equals(table)
    with pytest.raises(ValueError, match="runs past its end"):
        _skip(huge_list, 0, 9)
    # PyArrow skips a field 2 that is not a list, and reads fields in any order: the walk only takes the usual form.
    for odd in (b"\x15\x02\x18\x01\x00\x00", footer[2:4] + footer[:2] + footer[4:]):
        with pytest.raises(ValueError, match="does not start with its version and schema"):
            _file_mark(odd, None)

    # no such column, a leaf, a child of a group, a LIST group, a group inside one
    for name in ("missing", "sample_id", "inline", "tags", "list"):
        with pytest.raises(ValueError, match="no top-level group to mark as FILE"):
            mark_file_columns(plain, (name,))


def test_read_falls_back_to_row_groups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PyArrow refuses to read a nested string or binary column of more than 2 GiB in one piece."""

    def refuse(*_args: object, **_kwargs: object) -> None:
        msg = "Nested data conversions not implemented for chunked array outputs"
        raise pa.ArrowNotImplementedError(msg)

    table = pa.table({"n": [1, 2, 3]})
    pq.write_table(table, tmp_path / "t.parquet", row_group_size=1)
    monkeypatch.setattr(pq.ParquetFile, "read", refuse)
    assert read_parquet_with_pyarrow(str(tmp_path / "t.parquet"), {}, ["n", "missing"]).equals(table)
