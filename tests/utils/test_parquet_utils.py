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

import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.utils.parquet_utils import (
    FILE_REFERENCE_TYPE,
    _byte_lists_as_binary,
    _file_mark,
    empty_null_list_rows,
    mark_file_columns,
    open_parquet_file,
    read_parquet_with_pyarrow,
    write_parquet_with_cudf,
)


def test_mark_file_columns_changes_only_the_footer() -> None:
    """The FILE mark is five footer bytes on a top-level group, and ``open_parquet_file`` reads past it."""
    ref = dict.fromkeys(FILE_REFERENCE_TYPE.names) | {"uri": "s3://bucket/shard.tar", "offset": 512, "size": 1024}
    # A LIST group right before the FILE group and a leaf with a logical type: neither may be touched.
    table = pa.table(
        {
            "sample_id": ["s1", "s1", "s2", "s2"],
            "tags": pa.array([["a"], None, [], ["b"]]),
            "source_ref": pa.array([None, ref, {**ref, "inline": b"\x89PNG"}, None], FILE_REFERENCE_TYPE),
            "seen": pa.array([1, 2, 3, None], pa.timestamp("ns")),
        }
    )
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
    # and never counts them, and it refuses a schema that claims such a count.
    huge_count = b"\x80" * 5 + b"\x20"
    footer = marked[footer_start:-9] + b"\x09\xc8\x01\xf1" + huge_count + b"\x00"
    extended = marked[:footer_start] + footer + len(footer).to_bytes(4, "little") + b"PAR1"
    assert open_parquet_file(BytesIO(extended)).read().equals(table)
    with pytest.raises(ValueError, match="runs past its end"):
        _file_mark(b"\x15\x02\x19\xfc" + huge_count, None)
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


def test_read_adds_hive_partition_directories(tmp_path: Path) -> None:
    """``key=value`` directories become columns, decoded and typed as PyArrow's hive discovery does."""
    directory = tmp_path / "language=zh%2DHans" / "year=2024" / "kept=dir" / "none=__HIVE_DEFAULT_PARTITION__"
    directory.mkdir(parents=True)
    file_table = pa.table({"n": [1, 2], "kept": ["file", "file"]})
    pq.write_table(file_table, directory / "part.parquet")

    table = read_parquet_with_pyarrow(str(directory / "part.parquet"), {})
    assert table.schema.names == ["n", "kept", "language", "year", "none"]
    assert table.schema.types == [pa.int64(), pa.string(), pa.string(), pa.int32(), pa.null()]
    assert table.to_pylist()[0] == {"n": 1, "kept": "file", "language": "zh-Hans", "year": 2024, "none": None}
    # Only what was asked for, and a plain path gains nothing.
    assert read_parquet_with_pyarrow(str(directory / "part.parquet"), {}, ["year", "n"]).schema.names == ["n", "year"]
    pq.write_table(file_table, tmp_path / "plain.parquet")
    assert read_parquet_with_pyarrow(str(tmp_path / "plain.parquet"), {}).equals(file_table)


def test_byte_lists_as_binary_keeps_nulls_and_slices() -> None:
    """cuDF returns the bytes of a FILE group as ``list<uint8>``: they come back as binary, row for row."""
    inline = pa.array([[1], [97, 98], None, [], [99, 100, 101]], pa.list_(pa.uint8()))
    structs = pa.StructArray.from_arrays(
        [inline, pa.array(["u"] * 5)], names=["inline", "uri"], mask=pa.array([False, False, False, True, False])
    )
    column = pa.chunked_array([structs.slice(1), structs.slice(0, 0)])
    result = _byte_lists_as_binary(column)
    assert result.type == pa.struct([("inline", pa.binary()), ("uri", pa.string())])
    assert result.to_pylist() == [
        {"inline": b"ab", "uri": "u"},
        {"inline": None, "uri": "u"},
        None,
        {"inline": b"cde", "uri": "u"},
    ]
    assert _byte_lists_as_binary(pa.chunked_array([], structs.type)).type == result.type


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


def test_cudf_write_names_the_version_the_file_mark_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    """cuDF before 27.02 cannot write the mark: the error names the version, before anything reaches a GPU."""
    monkeypatch.setitem(sys.modules, "cudf", SimpleNamespace(__version__="26.10.00"))
    with pytest.raises(NotImplementedError, match=r"needs cuDF 27\.02 or later, found 26\.10\.00"):
        write_parquet_with_cudf(pa.table({"source_ref": [None]}), BytesIO(), file_columns={"source_ref"})
