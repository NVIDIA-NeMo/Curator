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

"""Centralized schema utilities for interleaved IO readers and writers.

All arrow-based readers/writers share these functions for type reconciliation
and schema alignment (null-fill + reorder).
"""

from __future__ import annotations

import json

import pyarrow as pa
from loguru import logger

from nemo_curator.tasks.interleaved import INTERLEAVED_SCHEMA, RESERVED_COLUMNS, InterleavedBatch
from nemo_curator.utils.storage_utils import FILE_REFERENCE_TYPE

_LARGE_COMPAT: dict[tuple[pa.DataType, pa.DataType], pa.DataType] = {
    (pa.large_string(), pa.string()): pa.large_string(),
    (pa.large_binary(), pa.binary()): pa.large_binary(),
}


_LEGACY_KEYS = {"path", "member", "byte_offset", "byte_size", "frame_index", "page", "bbox"}


def _parse_legacy_json(column: pa.ChunkedArray) -> list[dict[str, object]]:
    refs = [json.loads(value) if value else {} for value in column.to_pylist()]
    if not all(isinstance(ref, dict) for ref in refs):
        msg = "legacy source_ref JSON must be an object"
        raise ValueError(msg)
    if unknown := set().union(*refs) - _LEGACY_KEYS:
        msg = f"legacy source_ref JSON has keys with no column in the FILE layout: {sorted(unknown)}"
        raise ValueError(msg)
    return refs


def _uint8_lists_as_binary(lists: pa.ListArray) -> pa.Array:
    """Reinterpret ``list<uint8>`` as binary without copying: both are offsets over one byte buffer."""
    validity, offsets = lists.buffers()[:2]
    values = lists.values
    data = values.buffers()[1].slice(values.offset)
    return pa.Array.from_buffers(pa.binary(), len(lists), [validity, offsets, data], lists.null_count, lists.offset)


def _as_file_reference(column: pa.ChunkedArray) -> pa.ChunkedArray:
    """Cast a struct column to ``FILE_REFERENCE_TYPE`` by field name; fields it lacks become null, others raise.

    cuDF has no binary type and reads the ``inline`` child of a Parquet ``FILE`` group as ``list<uint8>``.
    """
    present = {f.name for f in column.type}
    if unknown := present - {f.name for f in FILE_REFERENCE_TYPE}:
        msg = f"source_ref struct has fields with no place in the FILE layout: {sorted(unknown)}"
        raise ValueError(msg)
    chunks = []
    for chunk in column.chunks:
        children = []
        for target in FILE_REFERENCE_TYPE:
            if target.name not in present:
                children.append(pa.nulls(len(chunk), target.type))
                continue
            child = chunk.field(target.name)
            is_bytes = pa.types.is_list(child.type) and child.type.value_type == pa.uint8()
            children.append(_uint8_lists_as_binary(child) if is_bytes else child.cast(target.type))
        chunks.append(pa.StructArray.from_arrays(children, fields=list(FILE_REFERENCE_TYPE), mask=chunk.is_null()))
    return pa.chunked_array(chunks, type=FILE_REFERENCE_TYPE)


def reconcile_schema(inferred: pa.Schema) -> pa.Schema:
    """Build a schema with canonical types for reserved columns and inferred types for passthrough.

    Avoids unsafe downcasts (e.g. large_string -> string) that cause offset
    overflow on large tables read via the pyarrow backend.
    """
    canonical = {f.name: f for f in INTERLEAVED_SCHEMA}
    fields: list[pa.Field] = []
    for f in inferred:
        if f.name not in canonical:
            # Unwrap dictionary encoding — it's a Parquet storage detail, not part of the logical type.
            col_type = f.type.value_type if pa.types.is_dictionary(f.type) else f.type
            fields.append(pa.field(f.name, col_type, nullable=f.nullable))
            continue
        target = canonical[f.name]
        resolved_type = _LARGE_COMPAT.get((f.type, target.type), target.type)
        fields.append(pa.field(f.name, resolved_type, nullable=target.nullable))
    return pa.schema(fields)


def resolve_schema(
    schema: pa.Schema | None,
    overrides: dict[str, pa.DataType] | None,
) -> pa.Schema | None:
    """Return the effective schema from user-supplied *schema* or *overrides*.

    Priority: *schema* > *overrides* merged on top of ``INTERLEAVED_SCHEMA`` > ``None``.

    If *schema* is provided and *overrides* is also provided, *overrides* are
    ignored and a warning is emitted.  Returns ``None`` if both are ``None``.
    """
    if schema is not None:
        if overrides:
            logger.warning("schema_overrides ignored because schema= is already set; use one or the other, not both")
        return schema
    if overrides:
        fields = {f.name: f for f in INTERLEAVED_SCHEMA}
        for name, dtype in overrides.items():
            orig = fields.get(name)
            nullable = orig.nullable if orig is not None else True
            metadata = orig.metadata if orig is not None else None
            fields[name] = pa.field(name, dtype, nullable=nullable, metadata=metadata)
        return pa.schema(list(fields.values()))
    return None


def align_table(table: pa.Table, target: pa.Schema) -> pa.Table:
    """Pad, reorder, and cast *table* to match *target* exactly.

    - Columns in *target* absent from *table* are added as null arrays.
    - Columns in *table* absent from *target* are dropped.
    - Column order matches *target*.

    Reserved INTERLEAVED_SCHEMA columns allow ``safe=False`` casts so that
    explicit large↔small type overrides work (e.g. ``large_string``→``string``
    for Parquet compat).  Passthrough (user-defined) columns always use
    ``safe=True`` so that overflow errors surface rather than silently corrupt
    data (e.g. ``large_string``→``string`` on a >2 GB column).
    """
    existing = set(table.schema.names)
    arrays: list[pa.Array] = []
    for field in target:
        if field.name in existing:
            col = table.column(field.name)
            if col.type != field.type:
                if field.name in RESERVED_COLUMNS:
                    safe = not (
                        (pa.types.is_large_string(col.type) and pa.types.is_string(field.type))
                        or (pa.types.is_large_binary(col.type) and pa.types.is_binary(field.type))
                    )
                else:
                    safe = True  # passthrough columns: surface overflow rather than corrupt
                col = col.cast(field.type, safe=safe)
            arrays.append(col)
        else:
            arrays.append(pa.nulls(table.num_rows, type=field.type))
    return pa.table(arrays, schema=target)


def align_interleaved_table(table: pa.Table, schema: pa.Schema | None = None) -> pa.Table:
    """Reconcile or strictly align an interleaved Arrow table.

    With ``schema=None``, reserved interleaved columns are cast to the canonical
    types while passthrough columns are preserved. With an explicit schema, the
    table is padded, reordered, and cast exactly to that schema.

    A ``source_ref`` column of JSON strings (the layout before the FILE struct) is
    converted first; a locator that is not an object, has keys with no column, or has
    a byte range that ``build_source_ref`` refuses raises ``ValueError``.
    """
    source_ref_index = table.schema.get_field_index("source_ref")
    source_ref = table.column(source_ref_index) if source_ref_index >= 0 else None
    if source_ref is not None and source_ref.type in (pa.string(), pa.large_string()):
        refs = _parse_legacy_json(source_ref)
        file_refs = []
        for ref in refs:
            path, offset, size = (ref.get(key) for key in ("path", "byte_offset", "byte_size"))
            if not all(value is None or type(value) is int for value in (offset, size)):
                msg = f"legacy source_ref JSON has a byte range that is not made of integers: {ref}"
                raise ValueError(msg)
            file_refs.append(InterleavedBatch.build_source_ref(None if path is None else str(path), offset, size))
        table = table.set_column(source_ref_index, "source_ref", pa.array(file_refs, type=FILE_REFERENCE_TYPE))
        for name, key, dtype in (
            ("source_member", "member", pa.string()),
            ("source_frame_index", "frame_index", pa.int32()),
            ("page_number", "page", pa.int64()),
            ("source_bbox", "bbox", pa.list_(pa.float64())),
        ):
            values = pa.array((ref.get(key) for ref in refs), type=dtype)
            index = table.schema.get_field_index(name)
            if index < 0:
                if values.null_count < len(values):
                    table = table.append_column(name, values)
            elif table.column(index).null_count == table.num_rows:
                # Readers null-fill the reserved columns before aligning, so an all-null column is not real data.
                table = table.set_column(index, name, values)
    elif source_ref is not None and pa.types.is_struct(source_ref.type) and source_ref.type != FILE_REFERENCE_TYPE:
        table = table.set_column(source_ref_index, "source_ref", _as_file_reference(source_ref))
    if schema is not None:
        return align_table(table, schema)
    reconciled = reconcile_schema(table.schema)
    return table if table.schema == reconciled else table.cast(reconciled)
