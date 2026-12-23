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

"""Megatron IndexedDataset (``.bin``/``.idx``) codec, atomic pair staging, and prefix merging.

Adapted from Megatron-LM's ``tools/merge_datasets.py`` and ``indexed_dataset.py``
(https://github.com/NVIDIA/Megatron-LM/blob/main/tools/merge_datasets.py).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import posixpath
import secrets
import struct
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, BinaryIO
from urllib.parse import urlsplit, urlunsplit

import numpy as np
from fsspec.core import url_to_fs
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem
from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from fsspec import AbstractFileSystem

INDEX_HEADER = b"MMIDIDX\x00\x00"
INDEX_VERSION = 1

# Header layout: 9-byte magic, uint64 version, uint8 dtype code, uint64 sequence count, uint64 document count.
_HEADER_STRUCT = struct.Struct("<9sQBQQ")
_INDEX_WRITE_CHUNK = 1_000_000
_COPY_BUFFER_BYTES = 8 * 1024 * 1024
_INT32_MAX = int(np.iinfo(np.int32).max)
_DEFAULT_SCHEME_PORTS = {"http": 80, "https": 443}

# Megatron-LM DType enum codes:
# https://github.com/NVIDIA/Megatron-LM/blob/64cbae55ac85cd73fbadbc3c0d715c8123c5e13b/megatron/core/datasets/indexed_dataset.py#L41
_CODE_TO_DTYPE: dict[int, type[np.number]] = {
    1: np.uint8,
    2: np.int8,
    3: np.int16,
    4: np.int32,
    5: np.int64,
    6: np.float64,
    7: np.float32,
    8: np.uint16,
}
_DTYPE_TO_CODE: dict[np.dtype, int] = {
    np.dtype(dtype).newbyteorder("="): code for code, dtype in _CODE_TO_DTYPE.items()
}


def code_to_dtype(code: int) -> type[np.number]:
    """Map a Megatron ``.idx`` numeric dtype code to its NumPy scalar type."""
    try:
        return _CODE_TO_DTYPE[code]
    except KeyError as exc:
        msg = f"Unsupported Megatron dtype code: {code}"
        raise ValueError(msg) from exc


def _sequence_pointers(lengths: np.ndarray, itemsize: int, start_offset: int = 0) -> np.ndarray:
    pointers = np.empty(lengths.shape, dtype=np.int64)
    if len(lengths):
        pointers[0] = 0
        # Accumulate in int64 so byte offsets never wrap past 2 GiB (np.int32 max).
        np.cumsum(lengths[:-1], dtype=np.int64, out=pointers[1:])
        pointers *= itemsize
        if start_offset:
            pointers += start_offset
    return pointers


def _canonical_path(fs: AbstractFileSystem, path: str) -> str:
    if isinstance(fs, LocalFileSystem):
        return os.path.realpath(fs._strip_protocol(path))
    return posixpath.normpath(path)


def _normalize_endpoint(endpoint: object) -> object:
    if not isinstance(endpoint, str):
        return endpoint
    parts = urlsplit(endpoint)
    if not parts.scheme or not parts.hostname:
        return endpoint.rstrip("/")
    scheme = parts.scheme.lower()
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    netloc = f"{host}:{port}" if port is not None and port != _DEFAULT_SCHEME_PORTS.get(scheme) else host
    return urlunsplit((scheme, netloc, parts.path.rstrip("/"), parts.query, ""))


def _storage_target(fs: AbstractFileSystem, storage_options: dict[str, Any] | None) -> tuple[Any, ...]:
    if isinstance(fs, LocalFileSystem):
        return ("local",)
    protocol = fs.protocol if isinstance(fs.protocol, tuple) else (fs.protocol,)
    opts = {**(getattr(fs, "storage_options", None) or {}), **(storage_options or {})}
    client_kwargs = opts.get("client_kwargs")
    client_ep = client_kwargs.get("endpoint_url") if isinstance(client_kwargs, Mapping) else None
    endpoint = _normalize_endpoint(opts.get("endpoint_url") or client_ep or getattr(fs, "endpoint_url", None))
    port = opts.get("port") or getattr(fs, "port", None)
    names = (
        opts.get("account_name") or getattr(fs, "account_name", None),
        opts.get("account_host") or getattr(fs, "account_host", None),
        opts.get("host") or getattr(fs, "host", None),
    )
    return (
        protocol,
        id(fs.store) if isinstance(fs, MemoryFileSystem) else None,
        endpoint,
        *(val.lower() if isinstance(val, str) else val for val in names),
        str(port) if port is not None else None,
    )


def _rm_if_exists(fs: AbstractFileSystem, path: str) -> None:
    try:
        fs.rm_file(path)
    except FileNotFoundError:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Failed to remove {path}: {exc}")


def _move_file(fs: AbstractFileSystem, src: str, dst: str) -> None:
    if isinstance(fs, LocalFileSystem):
        os.replace(fs._strip_protocol(src), fs._strip_protocol(dst))
    else:
        # Avoid AbstractFileSystem.mv/copy glob expansion on literal paths (e.g. "part[1]")
        # and extra expand_path metadata round trips on object stores.
        fs.cp_file(src, dst)
        fs.rm_file(src)


def _validate_length_chunk(sequence_lengths: Sequence[int] | np.ndarray) -> np.ndarray:
    arr = np.asarray(sequence_lengths)
    if arr.ndim != 1:
        msg = "sequence_lengths must be 1D"
        raise ValueError(msg)
    if len(arr) == 0:
        return np.empty(0, dtype="<i4")
    if not np.issubdtype(arr.dtype, np.integer):
        msg = f"sequence_lengths must have an integer dtype, got {arr.dtype}"
        raise ValueError(msg)
    if arr.min() < 0 or arr.max() > _INT32_MAX:
        msg = f"sequence_lengths values must be in [0, {_INT32_MAX}]"
        raise ValueError(msg)
    return np.ascontiguousarray(arr, dtype="<i4")


def _validate_doc_chunks(
    doc_chunks: Sequence[tuple[np.ndarray, int]],
    sequence_count: int,
    source: str,
) -> list[tuple[np.ndarray, int]]:
    validated: list[tuple[np.ndarray, int]] = []
    prev = 0
    for arr, seq_offset in doc_chunks:
        chunk = np.asarray(arr)
        if chunk.ndim != 1 or (len(chunk) and not np.issubdtype(chunk.dtype, np.integer)):
            msg = f"Invalid document indices in {source}"
            raise ValueError(msg)
        chunk_i64 = np.ascontiguousarray(chunk, dtype=np.int64)
        if len(chunk_i64):
            if int(chunk_i64[0]) + seq_offset < prev or (
                len(chunk_i64) > 1 and np.any(chunk_i64[1:] < chunk_i64[:-1])
            ):
                msg = f"Invalid document indices in {source}"
                raise ValueError(msg)
            prev = int(chunk_i64[-1]) + seq_offset
        validated.append((chunk_i64, seq_offset))
    if prev != sequence_count:
        msg = f"Invalid document indices in {source}"
        raise ValueError(msg)
    return validated


def _iter_chunks(arr: np.ndarray) -> Iterator[np.ndarray]:
    for start in range(0, len(arr), _INDEX_WRITE_CHUNK):
        yield arr[start : start + _INDEX_WRITE_CHUNK]


def _write_index_stream(
    stream: BinaryIO,
    dtype_code: int,
    itemsize: int,
    length_chunks: Sequence[np.ndarray],
    doc_chunks: Sequence[tuple[np.ndarray, int]] | None,
) -> None:
    sequence_count = sum(len(chunk) for chunk in length_chunks)
    document_count = (sequence_count + 1) if doc_chunks is None else (1 + sum(len(chunk) for chunk, _ in doc_chunks))

    stream.write(_HEADER_STRUCT.pack(INDEX_HEADER, INDEX_VERSION, dtype_code, sequence_count, document_count))

    for arr in length_chunks:
        stream.writelines(memoryview(chunk).cast("B") for chunk in _iter_chunks(arr))

    byte_offset = 0
    for arr in length_chunks:
        for chunk in _iter_chunks(arr):
            ptrs = _sequence_pointers(chunk.astype(np.int64, copy=False), itemsize, byte_offset)
            stream.write(memoryview(np.ascontiguousarray(ptrs, dtype="<i8")).cast("B"))
            byte_offset = int(ptrs[-1]) + int(chunk[-1]) * itemsize

    if doc_chunks is None:
        for start in range(0, sequence_count + 1, _INDEX_WRITE_CHUNK):
            stop = min(start + _INDEX_WRITE_CHUNK, sequence_count + 1)
            stream.write(memoryview(np.arange(start, stop, dtype="<i8")).cast("B"))
        return

    stream.write(struct.pack("<q", 0))
    for arr, seq_offset in doc_chunks:
        for chunk in _iter_chunks(arr):
            out = (chunk + np.int64(seq_offset)) if seq_offset else chunk
            stream.write(memoryview(np.ascontiguousarray(out, dtype="<i8")).cast("B"))


def write_index_chunks(
    idx_path: str,
    dtype: np.dtype | type[np.number],
    length_chunks: Sequence[Sequence[int] | np.ndarray],
    doc_chunks: Sequence[tuple[np.ndarray, int]] | None = None,
    *,
    fs: AbstractFileSystem,
) -> None:
    """Stream-write a Megatron ``.idx`` file from chunked length and document-index arrays."""
    np_dtype = np.dtype(dtype)
    try:
        dtype_code = _DTYPE_TO_CODE[np_dtype.newbyteorder("=")]
    except KeyError as exc:
        msg = f"Unsupported Megatron token dtype: {np_dtype}"
        raise ValueError(msg) from exc

    # Validate all inputs before opening idx_path so invalid arguments never truncate an existing file.
    validated_lengths = [_validate_length_chunk(chunk) for chunk in length_chunks]
    sequence_count = sum(len(chunk) for chunk in validated_lengths)
    validated_docs = _validate_doc_chunks(doc_chunks, sequence_count, idx_path) if doc_chunks is not None else None

    try:
        with fs.open(idx_path, "wb") as stream:
            _write_index_stream(stream, dtype_code, np_dtype.itemsize, validated_lengths, validated_docs)
    except BaseException:
        _rm_if_exists(fs, idx_path)
        raise


def read_index(
    idx_path: str,
    *,
    fs: AbstractFileSystem,
    bin_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, type[np.number]]:
    """Read and validate a Megatron ``.idx`` file and optionally verify its paired ``.bin`` size."""
    raw = fs.cat_file(idx_path)
    if len(raw) < _HEADER_STRUCT.size:
        msg = f"Truncated index header in {idx_path}: got {len(raw)} bytes"
        raise ValueError(msg)

    header, version, code, sequence_count, document_count = _HEADER_STRUCT.unpack_from(raw, 0)
    if header != INDEX_HEADER:
        msg = f"Invalid index header in {idx_path}: {header!r}"
        raise ValueError(msg)
    if version != INDEX_VERSION:
        msg = f"Unsupported index version in {idx_path}: {version}"
        raise ValueError(msg)
    dtype = code_to_dtype(code)

    expected_idx_bytes = _HEADER_STRUCT.size + sequence_count * 12 + document_count * 8
    if len(raw) != expected_idx_bytes:
        msg = f"Corrupt index {idx_path}: expected {expected_idx_bytes} bytes, got {len(raw)}"
        raise ValueError(msg)

    offset = _HEADER_STRUCT.size
    sequence_lengths = np.frombuffer(raw, dtype="<i4", count=sequence_count, offset=offset).astype(np.int32, copy=True)
    offset += sequence_lengths.nbytes
    raw_pointers = np.frombuffer(raw, dtype="<i8", count=sequence_count, offset=offset)
    offset += raw_pointers.nbytes
    document_indices = np.frombuffer(raw, dtype="<i8", count=document_count, offset=offset).astype(np.int64, copy=True)

    if sequence_count and sequence_lengths.min() < 0:
        msg = f"Negative sequence length in {idx_path}"
        raise ValueError(msg)
    itemsize = np.dtype(dtype).itemsize
    expected_pointers = _sequence_pointers(sequence_lengths.astype(np.int64, copy=False), itemsize)
    if not np.array_equal(raw_pointers, expected_pointers):
        msg = f"Corrupt sequence pointers in {idx_path}"
        raise ValueError(msg)
    if (
        document_count == 0
        or document_indices[0] != 0
        or document_indices[-1] != sequence_count
        or (document_count > 1 and np.any(document_indices[1:] < document_indices[:-1]))
    ):
        msg = f"Invalid document indices in {idx_path}"
        raise ValueError(msg)

    expected_bin_bytes = (int(expected_pointers[-1]) + int(sequence_lengths[-1]) * itemsize) if sequence_count else 0
    if bin_size is not None and bin_size != expected_bin_bytes:
        msg = (
            f"Binary/index byte-size mismatch for {idx_path}: .bin has {bin_size} bytes, "
            f".idx expects {expected_bin_bytes}"
        )
        raise ValueError(msg)
    return sequence_lengths, document_indices, dtype


def _rollback_commit(
    fs: AbstractFileSystem,
    backups: list[tuple[str, str]],
    published: list[str],
) -> None:
    for dst in reversed(published):
        _rm_if_exists(fs, dst)
    if backups:
        fs.invalidate_cache(posixpath.dirname(backups[0][0]))
    for dst, bak in reversed(backups):
        try:
            if not published and fs.exists(dst):
                _rm_if_exists(fs, bak)
            elif fs.exists(bak):
                _move_file(fs, bak, dst)
        except Exception as restore_exc:  # noqa: BLE001
            logger.warning(f"Failed to restore {dst} from {bak}: {restore_exc}")
            # Stop restoring .idx if .bin failed to restore so discovery never sees a dangling index.
            break


def _commit_pair(fs: AbstractFileSystem, prefix: str, staged_bin: str, staged_idx: str) -> None:
    bin_path, idx_path = prefix + ".bin", prefix + ".idx"
    backups: list[tuple[str, str]] = []
    published: list[str] = []
    fs.invalidate_cache(posixpath.dirname(idx_path))
    try:
        # Move existing .idx aside before .bin so a failed overwrite never pairs an old .idx with a new .bin.
        for dst, staged in ((idx_path, staged_idx), (bin_path, staged_bin)):
            if fs.exists(dst):
                bak = staged + ".bak"
                backups.append((dst, bak))
                _move_file(fs, dst, bak)
        for src, dst in ((staged_bin, bin_path), (staged_idx, idx_path)):
            published.append(dst)
            _move_file(fs, src, dst)
    except BaseException:
        _rollback_commit(fs, backups, published)
        raise

    for _, bak in backups:
        _rm_if_exists(fs, bak)


@contextlib.contextmanager
def staged_pair(fs: AbstractFileSystem, prefix: str) -> Iterator[tuple[str, str]]:
    """Stage writes to temporary ``.bin``/``.idx`` paths and commit them as a pair.

    Staging files end in ``.tmp`` so discovery ignores incomplete outputs. On
    exit, existing destination files are backed up, ``.bin`` then ``.idx`` are
    published, and backups are removed. Any write, interrupt, or commit error
    cleans up staging artifacts, rolls back published files/backups on best
    effort, and re-raises the original exception. Temp files are not fsynced
    before rename, and object stores do not provide multi-object atomicity.
    """
    token = secrets.token_hex(8)
    staged_bin, staged_idx = f"{prefix}.bin.{token}.tmp", f"{prefix}.idx.{token}.tmp"
    try:
        yield staged_bin, staged_idx
        _commit_pair(fs, prefix, staged_bin, staged_idx)
    except BaseException:
        _rm_if_exists(fs, staged_bin)
        _rm_if_exists(fs, staged_idx)
        raise


def _discover_prefix_pairs(input_fs: AbstractFileSystem, input_path: str, input_dir: str) -> list[tuple[str, int]]:
    input_fs.invalidate_cache(input_path)
    entries = input_fs.ls(input_path, detail=True)
    # Detect a file path from the single ls() response instead of issuing an extra isdir() round trip.
    if (
        len(entries) == 1
        and entries[0]["name"].rstrip("/") == input_path.rstrip("/")
        and entries[0].get("type") == "file"
    ):
        msg = f"Input path is not a directory: {input_dir}"
        raise NotADirectoryError(msg)

    bin_sizes: dict[str, int] = {}
    idx_prefixes: set[str] = set()
    for entry in entries:
        if entry.get("type") != "file":
            continue
        prefix, ext = posixpath.splitext(entry["name"])
        if ext == ".bin":
            size = entry.get("size")
            if size is None:
                msg = f"Filesystem did not report byte size for {entry['name']}"
                raise ValueError(msg)
            bin_sizes[prefix] = int(size)
        elif ext == ".idx":
            idx_prefixes.add(prefix)

    if missing_idx := bin_sizes.keys() - idx_prefixes:
        msg = f"Missing paired .idx file for prefix: {min(missing_idx)}"
        raise FileNotFoundError(msg)
    if missing_bin := idx_prefixes - bin_sizes.keys():
        msg = f"Missing paired .bin file for prefix: {min(missing_bin)}"
        raise FileNotFoundError(msg)
    if not idx_prefixes:
        msg = f"No valid file prefix pairs found in {input_dir}"
        raise ValueError(msg)

    return [(prefix, bin_sizes[prefix]) for prefix in sorted(idx_prefixes)]


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_argument_group(title="input data")
    group.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Path or URL to directory containing all document files to merge",
    )
    group = parser.add_argument_group(title="output data")
    group.add_argument(
        "--output-prefix",
        type=str,
        required=True,
        help="Path or URL to merged output file prefix",
    )
    return parser.parse_args()


def _write_merged_bin(
    input_fs: AbstractFileSystem,
    output_fs: AbstractFileSystem,
    prefix_pairs: list[tuple[str, int]],
    tmp_bin: str,
) -> None:
    # Conservative same-instance check avoids cross-account cp_file when storage_options differ.
    if len(prefix_pairs) == 1 and input_fs == output_fs:
        src_bin, expected_bytes = prefix_pairs[0][0] + ".bin", prefix_pairs[0][1]
        output_fs.cp_file(src_bin, tmp_bin)
        if (copied := output_fs.size(tmp_bin)) != expected_bytes:
            msg = f"Short/mismatched copy on {src_bin}: expected {expected_bytes} bytes, copied {copied}"
            raise OSError(msg)
        return

    with output_fs.open(tmp_bin, "wb") as out_bin:
        for prefix, expected_bytes in prefix_pairs:
            bin_path = prefix + ".bin"
            copied = 0
            with input_fs.open(bin_path, "rb") as src_bin:
                while chunk := src_bin.read(_COPY_BUFFER_BYTES):
                    out_bin.write(chunk)
                    copied += len(chunk)
            if copied != expected_bytes:
                msg = f"Short/mismatched read on {bin_path}: expected {expected_bytes} bytes, copied {copied}"
                raise OSError(msg)


def merge_file_prefixes(
    input_dir: str,
    output_prefix: str,
    *,
    input_storage_options: dict[str, Any] | None = None,
    output_storage_options: dict[str, Any] | None = None,
) -> None:
    """Merge all Megatron ``.bin``/``.idx`` pairs under ``input_dir`` into ``output_prefix``."""
    input_fs, input_path = url_to_fs(input_dir, **(input_storage_options or {}))
    prefix_pairs = _discover_prefix_pairs(input_fs, input_path, input_dir)

    output_fs, output_path = url_to_fs(output_prefix, **(output_storage_options or {}))
    if _storage_target(input_fs, input_storage_options) == _storage_target(output_fs, output_storage_options):
        canonical_in_dir = _canonical_path(input_fs, input_path)
        canonical_out = _canonical_path(output_fs, output_path)
        out_dir, out_name = (
            os.path.split(canonical_out) if isinstance(output_fs, LocalFileSystem) else posixpath.split(canonical_out)
        )
        if out_dir == canonical_in_dir and any(posixpath.basename(prefix) == out_name for prefix, _ in prefix_pairs):
            msg = f"output_prefix collides with an input prefix: {output_prefix}"
            raise ValueError(msg)

    # Validate all .idx headers, pointers, dtypes, and .bin byte lengths before copying any .bin bytes.
    first_prefix, first_bin_size = prefix_pairs[0]
    first_lengths, first_docs, dtype = read_index(first_prefix + ".idx", fs=input_fs, bin_size=first_bin_size)
    length_chunks: list[np.ndarray] = [first_lengths]
    doc_chunks: list[tuple[np.ndarray, int]] = [(first_docs[1:], 0)]
    sequence_offset = len(first_lengths)

    for prefix, bin_size in prefix_pairs[1:]:
        seq_lengths, doc_indices, shard_dtype = read_index(prefix + ".idx", fs=input_fs, bin_size=bin_size)
        if shard_dtype != dtype:
            msg = f"Dtype mismatch for {prefix}: expected {dtype.__name__}, got {shard_dtype.__name__}"
            raise ValueError(msg)
        length_chunks.append(seq_lengths)
        doc_chunks.append((doc_indices[1:], sequence_offset))
        sequence_offset += len(seq_lengths)

    if isinstance(output_fs, LocalFileSystem) and (parent := posixpath.dirname(output_path)):
        output_fs.makedirs(parent, exist_ok=True)

    with staged_pair(output_fs, output_path) as (tmp_bin, tmp_idx):
        _write_merged_bin(input_fs, output_fs, prefix_pairs, tmp_bin)
        write_index_chunks(tmp_idx, dtype, length_chunks, doc_chunks, fs=output_fs)


if __name__ == "__main__":
    args = get_args()
    merge_file_prefixes(args.input_dir, args.output_prefix)
