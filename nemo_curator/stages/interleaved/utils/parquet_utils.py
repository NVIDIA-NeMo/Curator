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

PyArrow (up to 26) can neither write nor open a file whose ``source_ref`` carries
the Parquet ``FILE`` logical type. On the CPU path the mark is therefore added to,
or taken out of, the file footer around PyArrow's own writer and reader; data pages
are not touched. The cuDF functions need a GPU and hold a whole file on it; writing
the mark needs cuDF 27.02 or later.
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


# ---------------------------------------------------------------- FILE logical type on the CPU path
# The mark is one field on the column's SchemaElement in the Thrift-encoded footer.
# shortcut: a hand-written footer walk, delete it once PyArrow reads and writes the FILE logical type (apache/arrow#50892)
_FILE = b"\x0c\x26\x00\x00"  # LogicalType union: field 19 (FILE), an empty struct


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:  # noqa: PLR2004
            return value, pos
        shift += 7


def _list_head(buf: bytes, pos: int) -> tuple[int, int, int]:
    """Item count, item type and first item's position of the Thrift list or set at `pos`."""
    size, item = buf[pos] >> 4, buf[pos] & 15
    pos += 1
    if size == 15:  # noqa: PLR2004
        size, pos = _varint(buf, pos)
    if size > len(buf) - pos:  # every item takes a byte or more, so this count is a lie: do not loop over it
        msg = "a list in the Parquet footer runs past its end"
        raise ValueError(msg)
    return size, item, pos


def _skip(buf: bytes, pos: int, kind: int, in_list: bool = False) -> int:  # noqa: PLR0911
    """Position after one Thrift compact value of type `kind` (the types a Parquet footer uses)."""
    if kind in (1, 2):  # bool: held by the field header, one byte inside a list
        return pos + in_list
    if kind == 3:  # noqa: PLR2004
        return pos + 1
    if kind in (4, 5, 6):
        return _varint(buf, pos)[1]
    if kind == 7:  # noqa: PLR2004
        return pos + 8
    if kind == 8:  # noqa: PLR2004
        size, pos = _varint(buf, pos)
        return pos + size
    if kind in (9, 10):
        size, item, pos = _list_head(buf, pos)
        for _ in range(size):
            pos = _skip(buf, pos, item, in_list=True)
        return pos
    if kind == 12:  # noqa: PLR2004
        return _struct(buf, pos)[1] + 1
    msg = f"Thrift type {kind} is not expected in a Parquet footer"
    raise ValueError(msg)


def _struct(buf: bytes, pos: int) -> tuple[list[tuple[int, int, int, int]], int]:
    """Fields of the struct at `pos` as (id, header position, value position, end), and its stop byte's position."""
    fields, fid = [], 0
    while buf[pos]:
        head, delta, kind = pos, buf[pos] >> 4, buf[pos] & 15
        pos += 1
        if delta:
            fid += delta
        else:
            zigzag, pos = _varint(buf, pos)
            fid = (zigzag >> 1) ^ -(zigzag & 1)
        end = _skip(buf, pos, kind)
        fields.append((fid, head, pos, end))
        pos = end
    return fields, pos


def _file_mark(footer: bytes, names: tuple[str, ...] | None) -> bytes:
    """`footer` with its top-level groups `names` marked as FILE, or with names=None every FILE mark removed."""
    # Every writer starts FileMetaData with version (field 1, an i32) and schema (field 2, a list of structs).
    # The walk takes only that form and stops after the schema: anywhere else PyArrow's reader may read the
    # bytes another way than this walk (it skips fields of a wrong type, and ignores a list's item type),
    # and an edit there could change what the rest of the footer means.
    pos = _varint(footer, 1)[1] + 1
    if footer[0] != 0x15 or footer[pos - 1] != 0x19 or footer[pos] & 15 != 12:  # noqa: PLR2004
        msg = "the Parquet footer does not start with its version and schema"
        raise ValueError(msg)
    count, _, pos = _list_head(footer, pos)
    out, done, open_groups, found = [], 0, [], set()
    for _ in range(count):  # SchemaElements, depth first: name is field 4, num_children 5, logicalType 10
        fields, stop = _struct(footer, pos)
        spans = {fid: (start, end) for fid, _, start, end in fields}
        name = footer[_varint(footer, spans[4][0])[1] : spans[4][1]].decode()
        if names is None:
            if fields[-1][0] == 10 and footer[slice(*spans[10])] == _FILE:  # noqa: PLR2004
                out.append(footer[done : fields[-1][1]])
                done = stop
        elif len(open_groups) == 1 and name in names and 5 in spans and 10 not in spans:  # noqa: PLR2004
            out += [footer[done:stop], bytes([(10 - fields[-1][0]) << 4 | 12]), _FILE]
            done = stop
            found.add(name)
        if open_groups:
            open_groups[-1] -= 1
        if 5 in spans:  # noqa: PLR2004
            open_groups.append(_varint(footer, spans[5][0])[0] >> 1)
        while open_groups and not open_groups[-1]:
            open_groups.pop()
        pos = stop + 1
    if names and (missing := set(names) - found):
        msg = f"no top-level group to mark as FILE: {sorted(missing)}"
        raise ValueError(msg)
    return b"".join([*out, footer[done:]])


def mark_file_columns(data: pa.Buffer | bytes, names: tuple[str, ...]) -> bytes:
    """The Parquet file `data` with its top-level groups `names` marked as the FILE logical type."""
    view = memoryview(data)
    start = len(view) - 8 - int.from_bytes(view[-8:-4], "little")
    footer = _file_mark(bytes(view[start:-8]), names)
    return b"".join((view[:start], footer, len(footer).to_bytes(4, "little"), b"PAR1"))


def open_parquet_file(fobj: BinaryIO) -> pq.ParquetFile:
    """Open a seekable Parquet file for reading, also one with ``FILE`` marks: PyArrow gets its footer without them."""
    try:
        return pq.ParquetFile(fobj, pre_buffer=True)
    except OSError as error:
        if "Logical type" not in str(error):  # only a FILE mark is handled here; a broken file keeps PyArrow's error
            raise
        fobj.seek(-8, 2)
        size = int.from_bytes(fobj.read(4), "little")
        fobj.seek(-8 - size, 2)
        try:
            footer = _file_mark(fobj.read(size), None)
        except (ValueError, LookupError, RecursionError) as walk_error:
            raise error from walk_error  # PyArrow skips fields the walk cannot follow: its error stands
        plain = b"".join((b"PAR1", footer, len(footer).to_bytes(4, "little"), b"PAR1"))
        return pq.ParquetFile(fobj, metadata=pq.read_metadata(pa.BufferReader(plain)), pre_buffer=True)


def read_parquet_with_pyarrow(
    path: str, storage_options: dict[str, Any], columns: Sequence[str] | None = None
) -> pa.Table:
    """Read *path*, or only those of *columns* that the file has."""
    fs, fs_path = url_to_fs(path, **storage_options)
    with fs.open(fs_path, "rb") as fobj:
        file = open_parquet_file(fobj)
        if columns is not None:
            present = set(file.schema_arrow.names)
            columns = [name for name in columns if name in present]
        try:
            return file.read(columns=columns)
        except pa.ArrowNotImplementedError:  # a nested string or binary column of more than 2 GiB
            groups = range(file.num_row_groups)
            return pa.concat_tables(file.read_row_group(i, columns=columns) for i in groups)


def read_parquet_with_cudf(
    path: str, storage_options: dict[str, Any], columns: Sequence[str] | None = None
) -> pa.Table:
    """Read *path*, or only those of *columns* that the file has, through cuDF."""
    import cudf

    # cuDF gets the bytes, not the path: given a path it inspects the file with PyArrow first (NVIDIA/cudf#25818).
    fs, fs_path = url_to_fs(path, **storage_options)
    raw = io.BytesIO(fs.cat_file(fs_path))
    schema = open_parquet_file(raw).schema_arrow
    if float16 := [f.name for f in schema if _has_float16(f.type) and (columns is None or f.name in columns)]:
        # cuDF hands the two bytes of each value back as a string.
        msg = f"cuDF cannot read the float16 columns {float16} of {path}: use backend='pyarrow' or leave them out"
        raise NotImplementedError(msg)
    raw.seek(0)
    # cuDF skips the names the file lacks.
    table = cudf.read_parquet(raw, columns=None if columns is None else list(columns)).to_arrow(preserve_index=False)
    return table.replace_schema_metadata()


def _has_float16(dtype: pa.DataType) -> bool:
    return pa.types.is_float16(dtype) or any(_has_float16(dtype.field(i).type) for i in range(dtype.num_fields))


def _cudf_type(dtype: pa.DataType) -> pa.DataType:
    """The type cuDF takes in place of *dtype*: it has no binary and no fixed-size list."""
    if pa.types.is_binary(dtype):
        return pa.string()
    if pa.types.is_large_binary(dtype):
        return pa.large_string()
    if pa.types.is_struct(dtype):
        return pa.struct([f.with_type(_cudf_type(f.type)) for f in dtype])
    if pa.types.is_fixed_size_list(dtype):
        return pa.list_(dtype.value_field)
    return dtype


def _binary_column_paths(schema: pa.Schema) -> set[str]:
    """Names of the binary columns of *schema*, a struct child as ``parent.child`` the way cuDF names it."""
    flat = schema.empty_table()
    while any(pa.types.is_struct(f.type) for f in flat.schema):
        flat = flat.flatten()
    return {f.name for f in flat.schema if pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type)}


def empty_null_list_rows(table: pa.Table) -> pa.Table:
    """Rebuild the list columns of *table* so that no null row spans child values.

    A cast from a fixed-size list leaves such rows, and every null row of a fixed-size
    list is one, so a fixed-size list with null rows becomes a list. cuDF writes such a row as a
    non-null list (NVIDIA/cudf#25819) and PyArrow before 25 refuses to write it (apache/arrow#24425).
    """
    # shortcut: top-level columns only, a fixed-size list inside a struct or a list is left as it is
    rows = pa.array(range(table.num_rows), pa.int64())
    for i, col in enumerate(table.columns):
        if pa.types.is_fixed_size_list(col.type) and col.null_count:
            col = col.cast(pa.list_(col.type.value_field))  # noqa: PLW2901
        if "list<" in str(col.type):
            table = table.set_column(i, table.field(i).with_type(col.type), col.take(rows))
    return table


def write_parquet_with_cudf(
    table: pa.Table,
    fobj: BinaryIO,
    file_columns: set[str] | None = None,
    **write_kwargs: Any,  # noqa: ANN401
) -> None:
    """Write *table* with *file_columns* annotated as ``FILE``; *write_kwargs* go to ``cudf.DataFrame.to_parquet``."""
    import cudf

    table = empty_null_list_rows(table)
    # cuDF has no binary type (NVIDIA/cudf#23492): bytes go in as strings and the named columns are written as binary.
    columns = [
        pc.cast(col, options=pc.CastOptions(target_type=_cudf_type(col.type), allow_invalid_utf8=True))
        for col in table.columns
    ]
    write_kwargs.setdefault("row_group_size_rows", 128_000)
    if file_columns:  # an argument only cuDF 27.02 and later know
        write_kwargs["file_columns"] = file_columns
    cudf.DataFrame.from_arrow(pa.table(columns, names=table.column_names)).to_parquet(
        fobj,
        index=False,
        output_as_binary=_binary_column_paths(table.schema),
        **write_kwargs,
    )
