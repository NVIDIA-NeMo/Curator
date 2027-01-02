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

from __future__ import annotations

import ctypes
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from fsspec.core import split_protocol, url_to_fs

from .base import BaseWriter

if TYPE_CHECKING:
    from fsspec import AbstractFileSystem

    from nemo_curator.tasks import DocumentBatch

    class _WritableBinaryStream(Protocol):
        def write(self, data: bytes | memoryview, /) -> int: ...


_SUPPORTED_WRITE_KWARGS = frozenset({"lines", "orient", "force_ascii", "compression", "storage_options"})
_CHUNK_TARGET_BYTES = 16 * 1024 * 1024
_MAX_CHUNK_ROWS = 16_384
_INT32_MAX_BYTES = (1 << 31) - 1
_ASCII_CTRL_LIMIT = 0x20
_ASCII_UPPER_BOUND = 0x80
_BYTE_QUOTE = 0x22
_BYTE_BACKSLASH = 0x5C

_MemchrFn = Callable[[int, int, int], int | None]


def _load_libc_memchr() -> _MemchrFn | None:
    """Resolve POSIX libc memchr for AVX2/AVX-512 byte-presence scans."""
    if os.name != "posix":
        return None
    try:
        libc = ctypes.CDLL(None)
        memchr: _MemchrFn = libc.memchr
        ctypes_fn = ctypes.cast(
            memchr, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t)
        )
        memchr = ctypes_fn
    except (OSError, AttributeError, ctypes.ArgumentError):
        return None
    return memchr


_LIBC_MEMCHR = _load_libc_memchr()


def _buf_contains_byte(u8: np.ndarray, byte_val: int) -> bool:
    if len(u8) == 0:
        return False
    if _LIBC_MEMCHR is not None:
        return _LIBC_MEMCHR(u8.ctypes.data, byte_val, len(u8)) is not None
    return bool(np.any(u8 == byte_val))


def _is_string_like(arrow_type: pa.DataType) -> bool:
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return True
    return hasattr(pa.types, "is_string_view") and pa.types.is_string_view(arrow_type)


def _type_contains_struct(arrow_type: pa.DataType) -> bool:
    if pa.types.is_struct(arrow_type):
        return True
    if pa.types.is_dictionary(arrow_type):
        return _type_contains_struct(arrow_type.value_type)
    if pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type):
        return _type_contains_struct(arrow_type.value_type)
    return False


def _is_type_arrow_serializable(arrow_type: pa.DataType) -> bool:
    if (
        pa.types.is_timestamp(arrow_type)
        or pa.types.is_date(arrow_type)
        or pa.types.is_time(arrow_type)
        or pa.types.is_duration(arrow_type)
        or pa.types.is_binary(arrow_type)
        or pa.types.is_large_binary(arrow_type)
        or pa.types.is_fixed_size_binary(arrow_type)
        or pa.types.is_decimal(arrow_type)
    ):
        return False
    if pa.types.is_dictionary(arrow_type):
        return _is_type_arrow_serializable(arrow_type.value_type)
    if pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type):
        return _is_type_arrow_serializable(arrow_type.value_type)
    if pa.types.is_struct(arrow_type):
        return all(_is_type_arrow_serializable(field.type) for field in arrow_type)
    return True


def _is_table_arrow_serializable(table: pa.Table, *, allow_structs: bool = True) -> bool:
    if len(set(table.column_names)) != table.num_columns:
        return False
    if not allow_structs and any(_type_contains_struct(field.type) for field in table.schema):
        return False
    return all(_is_type_arrow_serializable(field.type) for field in table.schema)


def _resolve_fast_path_options(write_kwargs: dict[str, object]) -> tuple[bool, str | None] | None:
    """Return (force_ascii, compression) when Arrow streaming can match pandas.to_json semantics."""
    for key, value in write_kwargs.items():
        if key not in _SUPPORTED_WRITE_KWARGS:
            return None
        if key == "lines" and value is not True:
            return None
        if key == "orient" and value != "records":
            return None
    compression = write_kwargs.get("compression", "infer")
    if compression is not None and not isinstance(compression, str):
        return None
    return bool(write_kwargs.get("force_ascii", False)), compression


def _scan_string_slice_buffers(arr: pa.Array) -> tuple[bool, bool, bool, bool]:
    """Inspect contiguous UTF-8 bytes via SIMD min/max + memchr.

    Returns (has_ctrl, has_non_ascii, has_backslash, has_quote).
    """
    o_buf = arr.buffers()[1]
    v_buf = arr.buffers()[2]
    if o_buf is None or v_buf is None or len(arr) == 0:
        return False, False, False, False

    offs = np.frombuffer(o_buf, dtype=np.int32, count=len(arr) + 1, offset=arr.offset * 4)
    base_off = int(offs[0])
    total_b = int(offs[-1]) - base_off
    if total_b <= 0:
        return False, False, False, False

    u8 = np.frombuffer(v_buf, dtype=np.uint8, count=total_b, offset=base_off)
    has_ctrl = int(u8.min()) < _ASCII_CTRL_LIMIT
    has_non_ascii = int(u8.max()) >= _ASCII_UPPER_BOUND
    has_bslash = _buf_contains_byte(u8, _BYTE_BACKSLASH)
    has_quote = _buf_contains_byte(u8, _BYTE_QUOTE)
    return has_ctrl, has_non_ascii, has_bslash, has_quote


def _escape_string_python(values: list[str | None], force_ascii: bool) -> pa.Array:
    encoder = json.encoder.encode_basestring_ascii if force_ascii else json.encoder.encode_basestring
    return pa.array(["null" if val is None else encoder(val) for val in values], type=pa.string())


def _escape_string_slice(arr: pa.Array, force_ascii: bool) -> pa.Array:
    """Encode a string-like Arrow array into non-null JSON string literals (or 'null')."""
    if not pa.types.is_string(arr.type):
        arr = arr.cast(pa.string())

    has_ctrl, has_non_ascii, has_bslash, has_quote = _scan_string_slice_buffers(arr)
    if has_ctrl or (force_ascii and has_non_ascii):
        return _escape_string_python(arr.to_pylist(), force_ascii)

    if has_bslash:
        arr = pc.replace_substring(arr, "\\", "\\\\")
    if has_quote:
        arr = pc.replace_substring(arr, '"', '\\"')

    quoted = pc.binary_join_element_wise('"', arr, '"', "")
    if arr.null_count > 0:
        return pc.if_else(arr.is_null(), "null", quoted)
    return quoted


def _format_plain_string_fragments(arr: pa.Array, force_ascii: bool) -> list[pa.Array | pa.Scalar]:
    """Return ['"', arr, '"'] when no escaping is needed so the caller fuses quotes in one join."""
    if not pa.types.is_string(arr.type):
        arr = arr.cast(pa.string())

    has_ctrl, has_non_ascii, has_bslash, has_quote = _scan_string_slice_buffers(arr)
    if not has_ctrl and not has_bslash and not has_quote and not (force_ascii and has_non_ascii):
        if arr.null_count == 0:
            return ['"', arr, '"']
        quoted = pc.binary_join_element_wise('"', arr, '"', "")
        return [pc.if_else(arr.is_null(), "null", quoted)]

    return [_escape_string_slice(arr, force_ascii)]


def _sanitize_nested_json(val: object) -> object:
    """Recursively convert non-finite floats (NaN/inf) to None for strict RFC-8259 JSON output."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, list):
        return [_sanitize_nested_json(item) for item in val]
    if isinstance(val, dict):
        return {k: _sanitize_nested_json(v) for k, v in val.items()}
    return val


def _dumps_nested_json(val: object, force_ascii: bool) -> str:
    return json.dumps(_sanitize_nested_json(val), ensure_ascii=force_ascii, allow_nan=False)


def _format_dictionary_values(dictionary: pa.Array, value_type: pa.DataType, force_ascii: bool) -> pa.Array:
    if _is_string_like(value_type):
        return _escape_string_slice(dictionary, force_ascii)
    if pa.types.is_integer(value_type):
        formatted = pc.cast(dictionary, pa.string())
        return pc.if_else(dictionary.is_null(), "null", formatted) if dictionary.null_count > 0 else formatted
    if pa.types.is_floating(value_type):
        vals = pc.cast(dictionary, pa.float64()) if pa.types.is_float32(value_type) else dictionary
        is_valid = pc.fill_null(pc.and_(pc.is_finite(vals), pc.invert(pc.is_nan(vals))), False)
        return pc.if_else(is_valid, pc.cast(vals, pa.string()), "null")
    if pa.types.is_boolean(value_type):
        return pc.if_else(pc.is_valid(dictionary), pc.if_else(dictionary, "true", "false"), "null")
    return pa.array(
        ["null" if val is None else _dumps_nested_json(val, force_ascii) for val in dictionary.to_pylist()],
        type=pa.string(),
    )


def _format_nested_or_object_slice(arr: pa.Array, force_ascii: bool) -> pa.Array:
    return pa.array(
        ["null" if val is None else _dumps_nested_json(val, force_ascii) for val in arr.to_pylist()],
        type=pa.string(),
    )


def _format_dictionary_slice(arr: pa.Array, force_ascii: bool) -> pa.Array:
    dict_values = _format_dictionary_values(arr.dictionary, arr.type.value_type, force_ascii)
    formatted = dict_values.take(arr.indices)
    return pc.if_else(arr.is_null(), "null", formatted) if arr.null_count > 0 else formatted


def _format_non_string_slice(arr: pa.Array, n_rows: int, force_ascii: bool) -> pa.Array:
    arrow_type = arr.type
    if pa.types.is_integer(arrow_type):
        formatted = pc.cast(arr, pa.string())
        return pc.if_else(arr.is_null(), "null", formatted) if arr.null_count > 0 else formatted
    if pa.types.is_floating(arrow_type):
        vals = pc.cast(arr, pa.float64()) if pa.types.is_float32(arrow_type) else arr
        is_valid = pc.fill_null(pc.and_(pc.is_finite(vals), pc.invert(pc.is_nan(vals))), False)
        return pc.if_else(is_valid, pc.cast(vals, pa.string()), "null")
    if pa.types.is_boolean(arrow_type):
        return pc.if_else(pc.is_valid(arr), pc.if_else(arr, "true", "false"), "null")
    if pa.types.is_null(arrow_type):
        repeated = pa.repeat(pa.scalar("null", type=pa.string()), n_rows)
        return repeated.combine_chunks() if isinstance(repeated, pa.ChunkedArray) else repeated
    if pa.types.is_dictionary(arrow_type):
        return _format_dictionary_slice(arr, force_ascii)
    return _format_nested_or_object_slice(arr, force_ascii)


def _prepare_string_slice(arr: pa.Array) -> pa.Array:
    n_rows = len(arr)
    if pa.types.is_string(arr.type) or n_rows == 0:
        return arr
    if pa.types.is_large_string(arr.type):
        o_buf = arr.buffers()[1]
        if o_buf is not None:
            offs = np.frombuffer(o_buf, dtype=np.int64, count=n_rows + 1, offset=arr.offset * 8)
            if int(offs[-1]) - int(offs[0]) < _INT32_MAX_BYTES:
                return arr.cast(pa.string())
    return arr


def _slice_chunked_column(col: pa.ChunkedArray, start: int, length: int) -> pa.Array:
    if col.num_chunks == 1:
        return col.chunk(0).slice(start, length)
    return col.slice(start, length).combine_chunks()


def _estimate_chunk_rows(table: pa.Table) -> int:
    n_rows = table.num_rows
    if n_rows <= 1:
        return n_rows
    avg_bytes_per_row = max(table.nbytes / n_rows, 1.0)
    target_rows = int(_CHUNK_TARGET_BYTES / avg_bytes_per_row)
    return min(n_rows, max(1, min(_MAX_CHUNK_ROWS, target_rows)))


@dataclass(slots=True)
class _PreparedColumns:
    cols: list[pa.ChunkedArray]
    col_is_str: list[bool]
    key_prefixes: list[pa.Scalar]
    force_ascii: bool


def _write_chunk(
    out_file: _WritableBinaryStream,
    prepared: _PreparedColumns,
    start: int,
    length: int,
) -> int:
    args: list[pa.Array | pa.Scalar] = []
    for ci, col in enumerate(prepared.cols):
        sl = _slice_chunked_column(col, start, length)
        args.append(prepared.key_prefixes[ci])
        if prepared.col_is_str[ci]:
            args.extend(_format_plain_string_fragments(_prepare_string_slice(sl), prepared.force_ascii))
        else:
            args.append(_format_non_string_slice(sl, length, prepared.force_ascii))
    args.append("}\n")
    args.append("")

    joined = pc.binary_join_element_wise(*args)
    if joined.null_count == 0 and len(joined) > 0:
        offs = np.frombuffer(joined.buffers()[1], dtype=np.int32, count=length + 1, offset=joined.offset * 4)
        mv = memoryview(joined.buffers()[2])[int(offs[0]) : int(offs[-1])]
        out_file.write(mv)
        return len(mv)

    payload = "".join(val for val in joined.to_pylist() if val is not None).encode("utf-8")
    out_file.write(payload)
    return len(payload)


def _write_arrow_jsonl(
    table: pa.Table,
    fs: AbstractFileSystem,
    fs_path: str,
    *,
    force_ascii: bool,
    compression: str | None,
) -> None:
    n_rows = table.num_rows
    n_cols = table.num_columns

    if n_rows == 0:
        with fs.open(fs_path, mode="wb", compression=compression):
            return

    if n_cols == 0:
        with fs.open(fs_path, mode="wb", compression=compression) as out_file:
            out_file.write(b"{}\n" * n_rows)
        return

    prepared = _PreparedColumns(
        cols=list(table.columns),
        col_is_str=[_is_string_like(col.type) for col in table.columns],
        key_prefixes=[
            pa.scalar(
                ("{" if ci == 0 else ",") + json.dumps(name, ensure_ascii=force_ascii) + ":",
                type=pa.string(),
            )
            for ci, name in enumerate(table.column_names)
        ],
        force_ascii=force_ascii,
    )

    chunk_rows = _estimate_chunk_rows(table)
    with fs.open(fs_path, mode="wb", compression=compression) as out_file:
        for start in range(0, n_rows, chunk_rows):
            length = min(chunk_rows, n_rows - start)
            _write_chunk(out_file, prepared, start, length)


@dataclass
class JsonlWriter(BaseWriter):
    """Writer that writes a DocumentBatch to a JSONL file."""

    # Additional kwargs for pandas.DataFrame.to_json
    file_extension: str = "jsonl"
    write_kwargs: dict[str, Any] = field(default_factory=dict)
    name: str = "jsonl_writer"

    def _write_arrow(self, table: pa.Table, file_path: str, *, allow_structs: bool = True) -> bool:
        """Stream Arrow columns directly to JSONL when write_kwargs are compatible with pandas.to_json."""
        resolved = _resolve_fast_path_options(self.write_kwargs)
        if resolved is None:
            return False

        if self.fields is not None:
            table = table.select(self.fields)
        if not _is_table_arrow_serializable(table, allow_structs=allow_structs):
            return False

        force_ascii, compression = resolved
        if not self.storage_options and not file_path.startswith(str(self.path)):
            fs, fs_path = url_to_fs(file_path)
        else:
            fs = self.fs
            _, fs_path = split_protocol(file_path)

        _write_arrow_jsonl(table, fs, fs_path, force_ascii=force_ascii, compression=compression)
        return True

    def write_data(self, task: DocumentBatch, file_path: str) -> None:
        """Write data to JSONL file using Arrow streaming when compatible, else pandas.DataFrame.to_json."""
        if _resolve_fast_path_options(self.write_kwargs) is not None:
            if isinstance(task.data, pa.Table):
                if self._write_arrow(task.data, file_path):
                    return
            else:
                df = task.to_pandas()
                if self.fields is not None:
                    df = df[self.fields]
                try:
                    table = pa.Table.from_pandas(df, preserve_index=False)
                except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError):
                    table = None
                if table is not None and self._write_arrow(table, file_path, allow_structs=False):
                    return
                write_kwargs = {
                    "lines": True,
                    "orient": "records",
                    "force_ascii": False,
                    **self.write_kwargs,
                }
                df.to_json(file_path, **write_kwargs)
                return

        df = task.to_pandas()
        if self.fields is not None:
            df = df[self.fields]

        write_kwargs = {
            "lines": True,
            "orient": "records",
            "force_ascii": False,
        }
        write_kwargs.update(self.write_kwargs)
        df.to_json(file_path, **write_kwargs)
