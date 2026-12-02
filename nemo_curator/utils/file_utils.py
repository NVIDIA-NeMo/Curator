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

import json
import os
import posixpath
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import fsspec
import pyarrow.parquet as pq
from fsspec.core import get_filesystem_class, split_protocol
from fsspec.implementations.local import LocalFileSystem
from fsspec.parquet import open_parquet_file
from fsspec.utils import infer_storage_options
from loguru import logger
from pyarrow.fs import FSSpecHandler, PyFileSystem

from nemo_curator.utils.atomic_io import write_json_atomically
from nemo_curator.utils.client_utils import is_remote_url

if TYPE_CHECKING:
    import tarfile
    from collections.abc import Iterable

    import pandas as pd
    import pyarrow as pa

FILETYPE_TO_DEFAULT_EXTENSIONS = {
    "parquet": [".parquet"],
    "jsonl": [".jsonl", ".json"],
    "megatron": [".bin", ".idx"],
}
# Byte ranges of a Parquet file closer than this are fetched as one request. Object stores are latency-bound:
# a few large requests per file cost about the same time as dozens of small ones, and far fewer are in flight.
# The price is bytes: a file whose row groups are smaller than this is fetched whole and held until it is decoded.
PARQUET_RANGE_MERGE_GAP = 16 * 1024 * 1024


def get_default_file_extensions(input_filetype: str) -> list[str]:
    """Return default file extensions for an input file type."""
    file_extensions = FILETYPE_TO_DEFAULT_EXTENSIONS.get(input_filetype)
    if file_extensions is None:
        msg = f"Unsupported filetype: {input_filetype}"
        raise ValueError(msg)
    return file_extensions


def get_fs(path: str, storage_options: dict[str, str] | None = None) -> fsspec.AbstractFileSystem:
    if not storage_options:
        storage_options = {}
    protocol, path = split_protocol(path)
    return get_filesystem_class(protocol)(**storage_options)


def read_json_file(path: str, fs: fsspec.AbstractFileSystem) -> dict[str, Any]:
    """Read JSON from an fsspec filesystem."""
    return json.loads(fs.read_text(path, encoding="utf-8"))


def write_json_file(path: str, payload: dict[str, Any], fs: fsspec.AbstractFileSystem) -> None:
    """Write JSON through fsspec, atomically for local filesystems."""
    if isinstance(fs, LocalFileSystem):
        write_json_atomically(Path(path), payload)
        return

    parent = posixpath.dirname(path)
    if parent:
        fs.makedirs(parent, exist_ok=True)
    fs.write_text(path, f"{json.dumps(payload, sort_keys=True)}\n", encoding="utf-8")


def read_parquet_file(path: str, fs: fsspec.AbstractFileSystem, columns: list[str] | None = None) -> pa.Table:
    """Read one Parquet file from an fsspec filesystem, or only *columns* of it.

    A plain remote file object reads ahead in large blocks around every column chunk, which makes a
    read of a few columns many times slower. Such a read therefore requests the byte ranges of the
    selected columns. The fetched bytes are held until they are decoded, so a read of every column
    (every byte, twice in memory) and a read of a local file (no round trips to save) use the plain
    file object.

    A byte range that failed to download is kept as its exception and raises when it is read. The file
    is then read through the plain file object, which is slower but retries each request.
    """
    if columns is not None and not isinstance(fs, LocalFileSystem):
        try:
            with open_parquet_file(
                path, fs=fs, columns=columns, engine="pyarrow", max_gap=PARQUET_RANGE_MERGE_GAP
            ) as source:
                return pq.read_table(source, columns=columns)
        except (OSError, TypeError) as error:
            logger.warning(f"Range read of {path} failed ({error!r}); reading it through a plain file object")
    return pq.read_table(path, columns=columns, filesystem=PyFileSystem(FSSpecHandler(fs)))


def is_not_empty(
    path: str, fs: fsspec.AbstractFileSystem | None = None, storage_options: dict[str, str] | None = None
) -> bool:
    if fs is not None and storage_options is not None:
        err_msg = "fs and storage_options cannot be provided together"
        raise ValueError(err_msg)
    elif fs is None:
        fs = get_fs(path, storage_options)

    return fs.exists(path) and fs.isdir(path) and fs.listdir(path)


def delete_dir(
    path: str, fs: fsspec.AbstractFileSystem | None = None, storage_options: dict[str, str] | None = None
) -> None:
    if fs is not None and storage_options is not None:
        err_msg = "fs and storage_options cannot be provided together"
        raise ValueError(err_msg)
    elif fs is None:
        fs = get_fs(path, storage_options)

    if fs.exists(path) and fs.isdir(path):
        fs.rm(path, recursive=True)


def create_or_overwrite_dir(
    path: str, fs: fsspec.AbstractFileSystem | None = None, storage_options: dict[str, str] | None = None
) -> None:
    """
    Creates a directory if it does not exist and overwrites it if it does.
    Warning: This function will delete all files in the directory if it exists.
    """
    if fs is not None and storage_options is not None:
        err_msg = "fs and storage_options cannot be provided together"
        raise ValueError(err_msg)
    elif fs is None:
        fs = get_fs(path, storage_options)

    if is_not_empty(path, fs):
        logger.warning(f"Output directory {path} is not empty. Deleting it.")
        delete_dir(path, fs)

    fs.mkdirs(path, exist_ok=True)


def filter_files_by_extension(
    files_list: list[str],
    keep_extensions: str | list[str],
) -> list[str]:
    filtered_files = []
    if isinstance(keep_extensions, str):
        keep_extensions = [keep_extensions]

    # Ensure that the extensions are prefixed with a dot
    file_extensions = tuple([s if s.startswith(".") else f".{s}" for s in keep_extensions])

    for file in files_list:
        if file.endswith(file_extensions):
            filtered_files.append(file)

    if len(files_list) != len(filtered_files):
        logger.warning("Skipped at least one file due to unmatched file extension(s).")

    return filtered_files


def _split_files_as_per_blocksize(
    sorted_file_sizes: list[tuple[str, int]], max_byte_per_chunk: int
) -> list[list[str]]:
    partitions = []
    current_partition = []
    current_size = 0

    for file, size in sorted_file_sizes:
        if current_size + size > max_byte_per_chunk:
            if current_partition:
                partitions.append(current_partition)
            current_partition = []
            current_size = 0
        current_partition.append(file)
        current_size += size
    if current_partition:
        partitions.append(current_partition)

    logger.debug(
        f"Split {len(sorted_file_sizes)} files into {len(partitions)} partitions with max size {(max_byte_per_chunk / 1024 / 1024):.2f} MB."
    )
    return partitions


def _gather_extention(path: str) -> str:
    """
    Gather the extension of a given path.
    Args:
        path: The path to get the extension from.
    Returns:
        The extension of the path.
    """
    name = posixpath.basename(path.rstrip("/"))
    return posixpath.splitext(name)[1][1:].casefold()


def _gather_file_records(  # noqa: PLR0913
    path: str,
    recurse_subdirectories: bool,
    keep_extensions: str | list[str] | None,
    storage_options: dict[str, str] | None,
    fs: fsspec.AbstractFileSystem | None,
    include_size: bool,
) -> list[tuple[str, int]]:
    """
    Gather file records from a given path.
    Args:
        path: The path to get the file paths from.
        recurse_subdirectories: Whether to recurse subdirectories.
        keep_extensions: The extensions to keep.
        storage_options: The storage options to use.
        fs: The filesystem to use.
        include_size: Whether to include the size of the files.
    Returns:
        A list of tuples (file_path, file_size).
    """
    fs = fs or fsspec.core.url_to_fs(path, **(storage_options or {}))[0]
    allowed_exts = (
        None
        if keep_extensions is None
        else {
            e.casefold().lstrip(".")
            for e in ([keep_extensions] if isinstance(keep_extensions, str) else keep_extensions)
        }
    )
    normalize = fs.unstrip_protocol if is_remote_url(path) else (lambda x: x)
    roots = fs.expand_path(path, recursive=False)
    records = []

    for root in roots:
        if fs.isdir(root):
            listing = fs.find(
                root,
                maxdepth=None if recurse_subdirectories else 1,
                withdirs=False,
                detail=include_size,
            )
            if include_size:
                entries = [(p, info.get("size")) for p, info in listing.items()]
            else:
                entries = [(p, None) for p in listing]

        elif fs.exists(root):
            entries = [(root, fs.info(root).get("size") if include_size else None)]
        else:
            entries = []

        for raw_path, raw_size in entries:
            if (allowed_exts is None) or (_gather_extention(raw_path) in allowed_exts):
                records.append((normalize(raw_path), -1 if include_size and raw_size is None else raw_size))

    return records


def get_all_file_paths_under(
    path: str,
    recurse_subdirectories: bool = False,
    keep_extensions: str | list[str] | None = None,
    storage_options: dict[str, str] | None = None,
    fs: fsspec.AbstractFileSystem | None = None,
) -> list[str]:
    """
    Get all file paths under a given path.
    Args:
        path: The path to get the file paths from.
        recurse_subdirectories: Whether to recurse subdirectories.
        keep_extensions: The extensions to keep.
        storage_options: The storage options to use.
        fs: The filesystem to use.
    Returns:
        A list of file paths.
    """
    return sorted(
        [
            p
            for p, _ in _gather_file_records(
                path, recurse_subdirectories, keep_extensions, storage_options, fs, include_size=False
            )
        ]
    )


def get_all_file_paths_and_size_under(  # noqa: PLR0913
    path: str,
    recurse_subdirectories: bool = False,
    keep_extensions: str | list[str] | None = None,
    storage_options: dict[str, str] | None = None,
    fs: fsspec.AbstractFileSystem | None = None,
    sort_by_size: bool = True,
) -> list[tuple[str, int]]:
    """
    Get all file paths and their sizes under a given path.
    Args:
        path: The path to get the file paths from.
        recurse_subdirectories: Whether to recurse subdirectories.
        keep_extensions: The extensions to keep.
        storage_options: The storage options to use.
        fs: The filesystem to use.
        sort_by_size: Whether to sort the files by size.
            If False, the files will be sorted by path instead.
    Returns:
        A list of tuples (file_path, file_size).
    """
    # sort by size or path
    return sorted(
        [
            (p, int(s))
            for p, s in _gather_file_records(
                path, recurse_subdirectories, keep_extensions, storage_options, fs, include_size=True
            )
        ],
        key=lambda x: x[1] if sort_by_size else x[0],
    )


def infer_protocol_from_paths(paths: Iterable[str]) -> str | None:
    """Infer a protocol from a list of paths, if any.

    Returns the first detected protocol scheme (e.g., "s3", "gcs", "gs", "abfs")
    or None for local paths.
    """
    for path in paths:
        opts = infer_storage_options(path)
        protocol = opts.get("protocol")
        if protocol and protocol not in {"file", "local"}:
            return protocol
    return None


def pandas_select_columns(df: pd.DataFrame, columns: list[str] | None, file_path: str) -> pd.DataFrame | None:
    """Project a Pandas DataFrame onto existing columns, logging warnings for missing ones.

    Returns the projected DataFrame. If no requested columns exist, returns None.
    """

    if columns is None:
        return df

    existing_columns = [col for col in columns if col in df.columns]
    missing_columns = [col for col in columns if col not in df.columns]

    if missing_columns:
        logger.warning(f"Columns {missing_columns} not found in {file_path}")

    if existing_columns:
        return df[existing_columns]

    logger.error(f"None of the requested columns found in {file_path}")
    return None


def check_output_mode(
    mode: Literal["overwrite", "append", "error", "ignore"],
    fs: fsspec.AbstractFileSystem,
    path: str,
    append_mode_implemented: bool = False,
) -> None:
    """
    Validate and act on the write mode for an output directory.

    Modes:
    - "overwrite": delete existing `output_dir` recursively if it exists.
    - "append": no-op here; raises if append is not implemented.
    - "error": raise FileExistsError if `output_dir` already exists.
    - "ignore": no-op.
    """
    normalized = mode.strip().lower()
    allowed = {"overwrite", "append", "error", "ignore"}
    if normalized not in allowed:
        msg = f"Invalid mode: {mode!r}. Allowed: {sorted(allowed)}"
        raise ValueError(msg)

    if normalized == "append" and append_mode_implemented is False:
        msg = "append mode is not implemented yet"
        raise NotImplementedError(msg)

    if normalized == "error" and fs.exists(path):
        msg = f"Output directory {path} already exists"
        raise FileExistsError(msg)

    if normalized == "overwrite":
        if fs.exists(path):
            msg = f"Removing output directory {path} for overwrite mode"
            logger.info(msg)
            delete_dir(path=path, fs=fs)
        else:
            msg = f"Overwrite mode: output directory {path} does not exist; nothing to remove"
            logger.info(msg)

    # For ignore/append/overwrite mode (we delete the directory earlier in overwrite mode)
    # So we need to create the directory
    fs.makedirs(path, exist_ok=True)


def infer_dataset_name_from_path(path: str, *, path_kind: Literal["file", "directory"] = "file") -> str:
    """Infer a dataset name from a path, handling both local and cloud storage paths.
    Args:
        path: Local path or cloud storage URL (e.g. s3://, abfs://)
        path_kind: Whether ``path`` identifies a file or directory.
    Returns:
        Inferred dataset name from the path
    """
    # Split protocol and path for cloud storage
    protocol, pure_path = split_protocol(path)
    if path_kind == "directory":
        return posixpath.basename(pure_path.rstrip("/")).lower()
    if protocol is None:
        # Local path handling
        first_file = Path(path)
        if first_file.parent.name and first_file.parent.name != ".":
            return first_file.parent.name.lower()
        return first_file.stem.lower()
    else:
        path_parts = pure_path.rstrip("/").split("/")
        if len(path_parts) <= 1:
            return path_parts[0]
        return path_parts[-1].lower()


def check_disallowed_kwargs(
    kwargs: dict,
    disallowed_keys: list[str],
    raise_error: bool = True,
) -> None:
    """Check if any of the disallowed keys are in provided kwargs
    Used for read/write kwargs in stages.
    Args:
        kwargs: The dictionary to check
        disallowed_keys: The keys that are not allowed.
        raise_error: Whether to raise an error if any of the disallowed keys are in the kwargs.
    Raises:
        ValueError: If any of the disallowed keys are in the kwargs and raise_error is True.
        Warning: If any of the disallowed keys are in the kwargs and raise_error is False.
    Returns:
        None
    """
    found_keys = set(kwargs).intersection(disallowed_keys)
    if raise_error and found_keys:
        msg = f"Unsupported keys in kwargs: {', '.join(found_keys)}"
        raise ValueError(msg)
    elif found_keys:
        msg = f"Unsupported keys in kwargs: {', '.join(found_keys)}"
        logger.warning(msg)


def _is_safe_path(path: str, base_path: str) -> bool:
    """
    Check if a path is safe for extraction (no path traversal).

    Args:
        path: The path to check
        base_path: The base directory for extraction

    Returns:
        True if the path is safe, False otherwise
    """
    # Normalize paths to handle different path separators and resolve '..' components
    full_path = os.path.normpath(os.path.join(base_path, path))
    base_path = os.path.normpath(base_path)

    # Check if the resolved path is within the base directory
    return os.path.commonpath([full_path, base_path]) == base_path


def tar_safe_extract(tar: tarfile.TarFile, path: str) -> None:
    """
    Safely extract a tar file, preventing path traversal attacks.

    Args:
        tar: The TarFile object to extract
        path: The destination path for extraction

    Raises:
        ValueError: If any member has an unsafe path
    """
    for member in tar.getmembers():
        # Check for absolute paths
        if os.path.isabs(member.name):
            msg = f"Absolute path not allowed: {member.name}"
            raise ValueError(msg)

        # Check for path traversal attempts
        if not _is_safe_path(member.name, path):
            msg = f"Path traversal attempt detected: {member.name}"
            raise ValueError(msg)

        # Check for dangerous file types
        if member.isdev():
            msg = f"Device files not allowed: {member.name}"
            raise ValueError(msg)

        # For symlinks, check that the target is also safe
        if member.issym() or member.islnk():
            if os.path.isabs(member.linkname):
                msg = f"Absolute symlink target not allowed: {member.name} -> {member.linkname}"
                raise ValueError(msg)
            if not _is_safe_path(member.linkname, path):
                msg = f"Symlink target outside extraction directory: {member.name} -> {member.linkname}"
                raise ValueError(msg)

        # Extract the member
        tar.extract(member, path)


def parse_bytes_string_to_int(size: float | str) -> int:
    """
    Taken from dask.utils.parse_bytes
    https://github.com/dask/dask/blob/3801bedc7c71c83f37e836af71f740974c0434b3/dask/utils.py#L1585
    Parse byte string to numbers.

    >>> parse_bytes('100')
    100
    >>> parse_bytes('100 MB')
    100000000
    >>> parse_bytes('100M')
    100000000
    >>> parse_bytes('5kB')
    5000
    >>> parse_bytes('5.4 kB')
    5400
    >>> parse_bytes('1kiB')
    1024
    >>> parse_bytes('1e6')
    1000000
    >>> parse_bytes('1e6 kB')
    1000000000
    >>> parse_bytes('MB')
    1000000
    >>> parse_bytes(123)
    123
    >>> parse_bytes('5 foos')
    Traceback (most recent call last):
        ...
    ValueError: Could not interpret 'foos' as a byte unit
    """
    byte_sizes = {
        "kB": 10**3,
        "MB": 10**6,
        "GB": 10**9,
        "TB": 10**12,
        "PB": 10**15,
        "KiB": 2**10,
        "MiB": 2**20,
        "GiB": 2**30,
        "TiB": 2**40,
        "PiB": 2**50,
        "B": 1,
        "": 1,
    }
    byte_sizes = {k.lower(): v for k, v in byte_sizes.items()}
    byte_sizes.update({k[0]: v for k, v in byte_sizes.items() if k and "i" not in k})
    byte_sizes.update({k[:-1]: v for k, v in byte_sizes.items() if k and "i" in k})

    if isinstance(size, (int, float)):
        return int(size)
    size = size.replace(" ", "")
    if not any(char.isdigit() for char in size):
        size = "1" + size

    for i in range(len(size) - 1, -1, -1):
        if not size[i].isalpha():
            break
    index = i + 1

    prefix = size[:index]
    suffix = size[index:]

    try:
        n = float(prefix)
    except ValueError as e:
        msg = f"Could not interpret '{prefix}' as a number"
        raise ValueError(msg) from e

    try:
        multiplier = byte_sizes[suffix.lower()]
    except KeyError as e:
        msg = f"Could not interpret '{suffix}' as a byte unit"
        raise ValueError(msg) from e

    result = n * multiplier
    return int(result)
