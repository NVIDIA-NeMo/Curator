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

"""The Parquet ``FILE`` logical type: a reference to bytes that live in another file.

``FILE_REFERENCE_TYPE`` is the struct a ``FILE`` column holds. PyArrow (up to 26) can
neither write nor open a file with a column marked as ``FILE``, so the mark is added
to, or taken out of, the file footer around PyArrow's own writer and reader; data
pages are not touched. The cuDF functions read and write the mark themselves (the
write needs cuDF 27.02 or later).
"""

from __future__ import annotations

import contextlib
import io
from typing import TYPE_CHECKING, Any, BinaryIO

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from fsspec.core import url_to_fs
from packaging.version import Version

if TYPE_CHECKING:
    from collections.abc import Sequence

FILE_REFERENCE_TYPE = pa.struct(
    [
        pa.field("uri", pa.string()),
        pa.field("offset", pa.int64()),
        pa.field("size", pa.int64()),
        pa.field("content_type", pa.string()),
        pa.field("checksum", pa.string()),
        pa.field("inline", pa.binary()),
    ]
)

# PyArrow before 25 refuses to write a null list row that spans child values (apache/arrow#24425).
# `major` is the release number alone, so a dev or nightly build counts as the release it leads to.
PYARROW_LT_25 = Version(pa.__version__).major < 25  # noqa: PLR2004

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


def _list_size(buf: bytes, pos: int) -> tuple[int, int]:
    """Item count and first item's position of the Thrift list at `pos`."""
    size, pos = buf[pos] >> 4, pos + 1
    if size == 15:  # noqa: PLR2004
        size, pos = _varint(buf, pos)
    if size > len(buf) - pos:  # every item takes a byte or more, so this count is a lie: do not loop over it
        msg = "a list in the Parquet footer runs past its end"
        raise ValueError(msg)
    return size, pos


def _skip(buf: bytes, pos: int, kind: int) -> int:
    """Position after one Thrift compact value of type `kind` (the types a SchemaElement uses)."""
    if kind in (1, 2):  # bool: held by the field header
        return pos
    if kind == 3:  # noqa: PLR2004
        return pos + 1
    if kind in (4, 5, 6):
        return _varint(buf, pos)[1]
    if kind == 8:  # noqa: PLR2004
        size, pos = _varint(buf, pos)
        return pos + size
    if kind == 12:  # noqa: PLR2004
        return _struct(buf, pos)[1] + 1
    msg = f"Thrift type {kind} is not expected in a Parquet schema"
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
    count, pos = _list_size(footer, pos)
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
        # Only a FILE mark is handled here; a broken file keeps PyArrow's error. PyArrow 19 words the error
        # for a mark as "Thrift LogicalType that is not recognized", later versions as "Logical type Undefined".
        if "Logical type" not in str(error) and "LogicalType" not in str(error):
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


def _add_partition_columns(table: pa.Table, fs_path: str, columns: Sequence[str] | None) -> pa.Table:
    """Append the ``key=value`` directories of *fs_path* that *table* lacks, as a PyArrow dataset read does.

    Only those in *columns*, when given. A column that the file has wins over a directory of the same name.
    """
    names = dict.fromkeys(part.partition("=")[0] for part in fs_path.split("/")[:-1] if part.find("=") > 0)
    names = [name for name in names if name not in table.column_names and (columns is None or name in columns)]
    if names:
        # Arrow decodes the values. It types a key over all files of a dataset; for one file that is int32 or string.
        hive = ds.HivePartitioning(pa.schema([(name, pa.string()) for name in names]))
        keys = ds.get_partition_keys(hive.parse(fs_path))
        for name in names:
            value = pa.scalar(keys.get(name))
            if value.is_valid:  # the directory that hive writes for a null value stays a null column
                with contextlib.suppress(pa.ArrowInvalid):
                    value = value.cast(pa.int32())
            table = table.append_column(name, pa.repeat(value, table.num_rows))
    return table


def read_parquet_with_pyarrow(
    path: str, storage_options: dict[str, Any], columns: Sequence[str] | None = None
) -> pa.Table:
    """Read *path*, or only those of *columns* that the file or its ``key=value`` directories have."""
    fs, fs_path = url_to_fs(path, **storage_options)
    with fs.open(fs_path, "rb") as fobj:
        file = open_parquet_file(fobj)
        in_file = set(file.schema_arrow.names)
        present = None if columns is None else [name for name in columns if name in in_file]
        try:
            table = file.read(columns=present)
        except pa.ArrowNotImplementedError:  # a nested string or binary column of more than 2 GiB
            groups = range(file.num_row_groups)
            table = pa.concat_tables(file.read_row_group(i, columns=present) for i in groups)
    return _add_partition_columns(table, fs_path, columns)


def empty_null_list_rows(table: pa.Table) -> pa.Table:
    """Rebuild the list columns of *table* so that no null row spans child values.

    A cast from a fixed-size list leaves such rows, and every null row of a fixed-size list is one, so a
    fixed-size list with null rows becomes a list. Writers call this where ``PYARROW_LT_25`` holds, and before
    every cuDF write: cuDF writes such a row as a non-null list (NVIDIA/cudf#25819).
    """
    # shortcut: top-level columns only, a fixed-size list inside a struct or a list is left as it is
    rows = pa.array(range(table.num_rows), pa.int64())
    for i, col in enumerate(table.columns):
        if pa.types.is_fixed_size_list(col.type) and col.null_count:
            col = col.cast(pa.list_(col.type.value_field))  # noqa: PLW2901
        if "list<" in str(col.type):
            table = table.set_column(i, table.field(i).with_type(col.type), col.take(rows))
    return table


# ---------------------------------------------------------------- cuDF: needs a GPU, holds a whole file on it
def read_parquet_with_cudf(
    path: str, storage_options: dict[str, Any], columns: Sequence[str] | None = None
) -> pa.Table:
    """Read *path*, or only those of *columns* that the file or its ``key=value`` directories have, through cuDF."""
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
    for i, column in enumerate(table.columns):
        if pa.types.is_struct(column.type) and any(_is_byte_list(f.type) for f in column.type):
            table = table.set_column(i, table.field(i).name, _byte_lists_as_binary(column))
    return _add_partition_columns(table.replace_schema_metadata(), fs_path, columns)


def _has_float16(dtype: pa.DataType) -> bool:
    return pa.types.is_float16(dtype) or any(_has_float16(dtype.field(i).type) for i in range(dtype.num_fields))


def _is_byte_list(dtype: pa.DataType) -> bool:
    return pa.types.is_list(dtype) and dtype.value_type == pa.uint8()


def _byte_lists_as_binary(column: pa.ChunkedArray) -> pa.ChunkedArray:
    """The struct *column* with its ``list<uint8>`` children as binary: cuDF reads the bytes of a ``FILE`` group so.

    Nothing is copied: both types are offsets over one byte buffer.
    """
    target = pa.struct([f.with_type(pa.binary()) if _is_byte_list(f.type) else f for f in column.type])
    chunks = []
    for chunk in column.chunks:
        children = []
        for i, field in enumerate(chunk.type):
            child = chunk.field(i)
            if _is_byte_list(field.type):
                validity, offsets = child.buffers()[:2]
                data = child.values.buffers()[1].slice(child.values.offset)
                buffers = [validity, offsets, data]
                child = pa.Array.from_buffers(pa.binary(), len(child), buffers, child.null_count, child.offset)
            children.append(child)
        chunks.append(pa.StructArray.from_arrays(children, fields=list(target), mask=chunk.is_null()))
    return pa.chunked_array(chunks, type=target)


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


def write_parquet_with_cudf(
    table: pa.Table,
    fobj: BinaryIO,
    file_columns: set[str] | None = None,
    **write_kwargs: Any,  # noqa: ANN401
) -> None:
    """Write *table* with *file_columns* marked as ``FILE``; *write_kwargs* go to ``cudf.DataFrame.to_parquet``."""
    import cudf

    table = empty_null_list_rows(table)
    # cuDF has no binary type (NVIDIA/cudf#23492): bytes go in as strings and the named columns are written as binary.
    columns = [
        pc.cast(col, options=pc.CastOptions(target_type=_cudf_type(col.type), allow_invalid_utf8=True))
        for col in table.columns
    ]
    write_kwargs.setdefault("row_group_size_rows", 128_000)
    if file_columns:
        # `release` leaves out the nightly suffix, so 27.02.00a47 counts as 27.02.
        if Version(cudf.__version__).release < (27, 2):
            msg = f"marking {sorted(file_columns)} as FILE needs cuDF 27.02 or later, found {cudf.__version__}"
            raise NotImplementedError(msg)
        write_kwargs["file_columns"] = file_columns
    cudf.DataFrame.from_arrow(pa.table(columns, names=table.column_names)).to_parquet(
        fobj,
        index=False,
        output_as_binary=_binary_column_paths(table.schema),
        **write_kwargs,
    )
