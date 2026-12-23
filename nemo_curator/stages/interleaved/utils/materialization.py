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

import io
import operator
import tarfile
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import unquote

import fsspec
import pandas as pd
from fsspec.core import url_to_fs
from loguru import logger
from PIL import Image as _Image

from nemo_curator.tasks import InterleavedBatch

from .validation_utils import resolve_storage_options

if TYPE_CHECKING:
    from collections.abc import Sequence

# Exact columns added by InterleavedBatch.with_parsed_source_ref_columns(prefix="_src_").
# Drop only these — not everything starting with "_src_" — to preserve user passthrough columns.
_SRC_PARSE_COLS = ("_src_uri", "_src_member", "_src_offset", "_src_size", "_src_frame_index")

_TOO_LARGE = "larger than max_bytes"


class _ClassifiedRows(NamedTuple):
    tar_extract: dict[str, list[tuple[int, str, int | None]]]
    range_read: dict[str, list[tuple[int, str, int, int | None, int | None]]]
    missing: list[int]
    refused: dict[int, str]


def _uri_allowed(uri: str, prefixes: tuple[str, ...]) -> bool:
    """Whether *uri* starts with one of *prefixes* and cannot name anything outside it.

    URL parsers drop tabs and newlines and resolve ``..``, also before ``?`` or ``#``, each a little
    differently. So a uri with ``..``, with a character that is not printable or with an fsspec chain
    (``::``) is refused, percent-encoded or not, rather than parsed here a further way.
    """
    plain = unquote(uri)
    return uri.startswith(prefixes) and plain.isprintable() and ".." not in plain and "::" not in plain


async def _refuse_redirect(response: object) -> None:
    """Status hook for aiohttp: under a prefix list a redirect is an error, because it could lead anywhere."""
    if 300 <= response.status < 400:  # noqa: PLR2004
        msg = f"{response.url} redirects, and a uri prefix list allows no redirect"
        raise PermissionError(msg)


def _options_for(path: str, storage_options: dict[str, object], *, no_redirects: bool) -> dict[str, object]:
    """*storage_options* for *path*, with redirects refused for an HTTP uri when *no_redirects* is set."""
    if not (no_redirects and path.lower().startswith(("http://", "https://"))):
        return storage_options
    # Request options, not session options: fsspec sends them with every request, whatever session the caller set up.
    return {**storage_options, "allow_redirects": False, "raise_for_status": _refuse_redirect}


def _classify_rows(
    df: pd.DataFrame,
    image_mask: pd.Series,
    prefixes: tuple[str, ...] | None = None,
    max_bytes: int | None = None,
) -> _ClassifiedRows:
    """Partition pending image rows into two I/O strategy groups.

    - tar_extract: has adjacent member metadata but no FILE range (or a zero-size one)
    - range_read: external FILE reference (whole file or byte range)
    - missing: FILE uri is absent
    - refused: a byte range that ``build_source_ref`` refuses (negative, or an offset without a size),
      a uri outside *prefixes*, or a recorded size above *max_bytes*; each with its error text
    """
    tar_extract: dict[str, list[tuple[int, str, int | None]]] = {}
    range_read: dict[str, list[tuple[int, str, int, int | None, int | None]]] = {}
    missing: list[int] = []
    refused: dict[int, str] = {}

    pending = df[image_mask]
    frames = pending.get("_src_frame_index", [None] * len(pending))
    # Column-wise: a lookup per row is too slow on large batches.
    for idx, uri, raw_member, raw_offset, raw_size, raw_frame in zip(
        pending.index, *(pending[f"_src_{name}"] for name in ("uri", "member", "offset", "size")), frames, strict=True
    ):
        if pd.isna(uri) or uri == "":
            missing.append(idx)
            continue

        path_str = str(uri)
        has_member = pd.notna(raw_member) and raw_member != ""
        frame_idx = None if pd.isna(raw_frame) else int(raw_frame)
        offset = 0 if pd.isna(raw_offset) else int(raw_offset)
        size = None if pd.isna(raw_size) else int(raw_size)
        # A file from elsewhere can hold what build_source_ref refuses: a negative offset reads from the end.
        if offset < 0 or (size is None and offset) or (size is not None and size < 0):
            refused[idx] = "invalid byte range"
            continue
        if prefixes is not None and not _uri_allowed(path_str, prefixes):
            refused[idx] = "uri not allowed"
            continue
        if max_bytes is not None and size is not None and size > max_bytes:
            refused[idx] = _TOO_LARGE
            continue

        # A zero-size member is extracted from its tar: an empty byte range is not a valid S3 request.
        if size or not has_member:
            label = str(raw_member) if has_member else path_str
            range_read.setdefault(path_str, []).append((idx, label, offset, size, frame_idx))
        else:
            tar_extract.setdefault(path_str, []).append((idx, str(raw_member), frame_idx))

    return _ClassifiedRows(tar_extract=tar_extract, range_read=range_read, missing=missing, refused=refused)


def _frame_pixel_bytes(img: _Image.Image) -> int:
    """Bytes the pixels of the current TIFF frame take once decoded, as its header states them.

    Tags 256 and 257 are the stored size (``img.size`` is swapped for a rotated frame), 322 and 323 the tile
    size: the decoder holds one whole tile, also when the image is smaller.
    """
    tags = img.tag_v2
    sample = 4 if img.mode in ("I", "F") else 2 if img.mode.startswith("I;16") else 1
    return max(tags[256], tags.get(322, 0)) * max(tags[257], tags.get(323, 0)) * len(img.getbands()) * sample


def _extract_tiff_frame(tiff_bytes: bytes, frame_index: int, max_bytes: int | None = None) -> bytes | str | None:
    """Extract a single frame from a multi-frame TIFF, returning it as a single-frame TIFF.

    Returns the raw bytes unchanged if the data is not a TIFF, ``None`` if the frame cannot be read, and
    ``_TOO_LARGE`` if its pixels (or one tile of it) take more than *max_bytes*.
    """
    try:
        with _Image.open(io.BytesIO(tiff_bytes)) as img:
            if img.format != "TIFF":
                return tiff_bytes
            if frame_index >= getattr(img, "n_frames", 1):
                return None
            img.seek(frame_index)
            # A small compressed frame can decode to gigabytes, so its header decides, before any decode.
            # shortcut: trusts the header as Pillow parses it, so a crafted TIFF (a huge strip table, a tile size
            # Pillow skips) still costs far more; a real bound needs the decode in a memory-limited process.
            if max_bytes is not None and _frame_pixel_bytes(img) > max_bytes:
                return _TOO_LARGE
            # Copy forces a full pixel decode before the context manager closes the source.
            # We intentionally do NOT reuse the source compression (e.g. JPEG-in-TIFF) because
            # lossy codecs (JPEG) do not support alpha channels and corrupt RGBA frames.
            frame = img.copy()
        buf = io.BytesIO()
        frame.save(buf, format="TIFF")
        return buf.getvalue()
    except Exception:  # noqa: BLE001  Pillow raises many types on bad image data; each is this row's error
        return None


def _read_member(tf: tarfile.TarFile, member: str, limit: int) -> bytes | None:
    """Up to *limit* bytes of *member* (all of them for -1), or None when the archive has no such file."""
    try:
        extracted = tf.extractfile(member)
    except KeyError:
        return None
    return None if extracted is None else extracted.read(limit)


def _fill_tar_extract_rows(  # noqa: PLR0913
    groups: dict[str, list[tuple[int, str, int | None]]],
    storage_options: dict[str, object],
    binary_values: list[object],
    error_values: list[str | None],
    max_bytes: int | None = None,
    no_redirects: bool = False,
) -> None:
    """Open each tar once and extract all needed members sequentially, reading at most *max_bytes* + 1 of each."""
    limit = -1 if max_bytes is None else max_bytes + 1
    for path, keyed_rows in groups.items():
        key_cache: dict[str, bytes | None] = {}
        try:
            options = _options_for(path, storage_options, no_redirects=no_redirects)
            with fsspec.open(path, mode="rb", **options) as fobj, tarfile.open(fileobj=fobj, mode="r:*") as tf:
                # Archive order: a backward seek in a compressed tar decompresses again from the start.
                offsets = {m.name: m.offset for m in tf.getmembers()}
                for idx, member, frame_idx in sorted(keyed_rows, key=lambda row: offsets.get(row[1], -1)):
                    if member not in key_cache:
                        key_cache[member] = _read_member(tf, member, limit)

                    payload = key_cache[member]
                    if payload is None:
                        error_values[idx] = f"missing member '{member}'"
                        continue
                    if max_bytes is not None and len(payload) > max_bytes:
                        error_values[idx] = _TOO_LARGE
                        continue

                    if frame_idx is not None:
                        payload = _extract_tiff_frame(payload, frame_idx, max_bytes)
                        if not isinstance(payload, bytes):
                            error_values[idx] = payload or f"failed to extract frame {frame_idx} from '{member}'"
                            continue

                    binary_values[idx] = payload
                    error_values[idx] = None
        # A broken or crafted archive raises many types (EOFError, zlib.error, LZMAError, RecursionError on a
        # link loop, MemoryError on a huge name), and so does a uri fsspec cannot open: each is these rows' error.
        except Exception:  # noqa: BLE001
            for idx, *_ in keyed_rows:
                error_values[idx] = "failed to read path"


def _scatter_range_blobs(  # noqa: PLR0913
    blobs: list[object],
    range_keys: list[tuple[str, int, int | None]],
    unique_ranges: dict[tuple[str, int, int | None], list[tuple[int, str, int | None]]],
    binary_values: list[object],
    error_values: list[str | None],
    max_bytes: int | None = None,
) -> None:
    """Distribute deduplicated range-read results, extracting TIFF frames as needed."""
    for key, blob in zip(range_keys, blobs, strict=True):
        if isinstance(blob, Exception):
            for idx, member, _fi in unique_ranges[key]:
                error_values[idx] = f"range read error for member '{member}'"
        elif blob is None or (key[2] is not None and len(blob) != key[2]):
            # A truncated or replaced source returns fewer bytes than the locator records.
            for idx, member, _fi in unique_ranges[key]:
                error_values[idx] = f"incomplete range read for member '{member}'"
        elif max_bytes is not None and len(blob) > max_bytes:  # a read without a recorded size, cut one byte past
            for idx, *_ in unique_ranges[key]:
                error_values[idx] = _TOO_LARGE
        else:
            raw = bytes(blob) if not isinstance(blob, bytes) else blob
            for idx, member, frame_idx in unique_ranges[key]:
                payload = _extract_tiff_frame(raw, frame_idx, max_bytes) if frame_idx is not None else raw
                if isinstance(payload, bytes):
                    binary_values[idx] = payload
                    error_values[idx] = None
                else:
                    error_values[idx] = payload or f"failed to extract frame {frame_idx} from '{member}'"


def _build_global_range_index(
    groups: dict[str, list[tuple[int, str, int, int | None, int | None]]],
    storage_options: dict[str, object],
    error_values: list[str | None],
    no_redirects: bool = False,
) -> list[tuple[object, dict[tuple[str, int, int | None], list[tuple[int, str, int | None]]]]]:
    """Resolve filesystem paths and build per-filesystem deduplicated range indices.

    Returns a list of ``(fs, unique_ranges)`` pairs — one entry per distinct
    filesystem.  *unique_ranges* maps ``(fs_path, offset, size)`` to the rows
    that need that byte range.  Returns an empty list if no valid paths exist.

    Paths are grouped by filesystem instance (fsspec caches instances per
    protocol and storage options), so ``cat_ranges`` is called once per
    connection pool.  Batches that span multiple storage backends (e.g.
    local + S3) are handled correctly — each backend gets its own call.
    """
    if not groups:
        return []

    # id(fs) -> (fs, unique_ranges); fsspec caches fs instances so same-backend
    # paths naturally share the same id.
    fs_groups: dict[int, tuple[object, dict[tuple[str, int, int | None], list[tuple[int, str, int | None]]]]] = {}

    for path, entries in groups.items():
        try:
            fs, fs_path = url_to_fs(path, **_options_for(path, storage_options, no_redirects=no_redirects))
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            logger.warning("Failed to resolve filesystem for path {!r}: {}", path, exc)
            for idx, *_ in entries:
                error_values[idx] = "failed to resolve filesystem"
            continue

        fs_id = id(fs)
        if fs_id not in fs_groups:
            fs_groups[fs_id] = (fs, {})

        _, unique_ranges = fs_groups[fs_id]
        for idx, member, offset, size, frame_idx in entries:
            unique_ranges.setdefault((fs_path, offset, size), []).append((idx, member, frame_idx))

    return list(fs_groups.values())


def _fill_range_read_rows(  # noqa: PLR0913
    groups: dict[str, list[tuple[int, str, int, int | None, int | None]]],
    storage_options: dict[str, object],
    binary_values: list[object],
    error_values: list[str | None],
    max_bytes: int | None = None,
    no_redirects: bool = False,
) -> None:
    """Batch byte-range reads grouped by filesystem, calling cat_ranges once per backend.

    Deduplicates identical (path, offset, size) tuples globally so the same
    byte range is only fetched once even if referenced by multiple rows.
    Correctly handles batches that span multiple storage backends (e.g. local
    files mixed with remote files) by dispatching each group to its own fs.
    """
    for fs, unique_ranges in _build_global_range_index(groups, storage_options, error_values, no_redirects):
        if not unique_ranges:
            continue

        range_keys = list(unique_ranges.keys())
        cat_paths = [fp for fp, _, _ in range_keys]
        cat_starts = [off for _, off, _ in range_keys]
        whole = None if max_bytes is None else max_bytes + 1  # a read without a size stops one byte past the cap
        cat_ends = [whole if sz is None else off + sz for _, off, sz in range_keys]

        try:
            blobs = fs.cat_ranges(cat_paths, cat_starts, cat_ends)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("cat_ranges failed ({} ranges): {}", len(range_keys), exc)
            for entries in unique_ranges.values():
                for idx, *_ in entries:
                    error_values[idx] = "cat_ranges failed"
            continue

        _scatter_range_blobs(blobs, range_keys, unique_ranges, binary_values, error_values, max_bytes)


def _fill_materialized_bytes(  # noqa: PLR0913
    df: pd.DataFrame,
    image_mask: pd.Series,
    *,
    storage_options: dict[str, object],
    binary_values: list[object],
    error_values: list[str | None],
    uri_prefixes: tuple[str, ...] | None = None,
    max_bytes: int | None = None,
) -> None:
    classified = _classify_rows(df, image_mask, uri_prefixes, max_bytes)

    for idx in classified.missing:
        error_values[idx] = "missing path"
    for idx, why in classified.refused.items():
        error_values[idx] = why

    no_redirects = uri_prefixes is not None  # a redirect could lead out of the prefixes
    _fill_tar_extract_rows(
        classified.tar_extract, storage_options, binary_values, error_values, max_bytes, no_redirects
    )
    _fill_range_read_rows(classified.range_read, storage_options, binary_values, error_values, max_bytes, no_redirects)


def _init_materialization_buffers(df: pd.DataFrame) -> tuple[list[object], list[str | None]]:
    error_values = (
        df["materialize_error"].astype("object").tolist() if "materialize_error" in df.columns else [None] * len(df)
    )
    binary_values = (
        df["binary_content"].astype("object").tolist() if "binary_content" in df.columns else [None] * len(df)
    )
    return binary_values, error_values


def _build_image_mask(
    df: pd.DataFrame,
    *,
    only_missing_binary: bool,
    image_content_types: tuple[str, ...] | None,
) -> pd.Series:
    image_mask = (
        (df["modality"] == "image") if "modality" in df.columns else pd.Series(False, index=df.index, dtype=bool)
    )
    if image_content_types is not None and "content_type" in df.columns:
        image_mask &= df["content_type"].isin(image_content_types)
    if only_missing_binary and "binary_content" in df.columns:
        image_mask &= df["binary_content"].isna()
    return image_mask


def _task_with_dataframe(task: InterleavedBatch, df: pd.DataFrame) -> InterleavedBatch:
    return InterleavedBatch(
        dataset_name=task.dataset_name,
        data=df,
        _metadata=task._metadata,
        _stage_perf=task._stage_perf,
    )


def materialize_task_binary_content(  # noqa: PLR0913
    task: InterleavedBatch,
    *,
    io_kwargs: dict[str, object] | None = None,
    only_missing_binary: bool = True,
    image_content_types: tuple[str, ...] | None = None,
    uri_prefixes: Sequence[str] | str | None = None,
    max_bytes: int | None = None,
) -> InterleavedBatch:
    """Return a task with image-row binary content materialized from source_ref.

    Dispatches to two I/O strategies based on source_ref contents:
    - range_read: external FILE reference -> deduplicated fs.cat_ranges()
    - tar_extract: adjacent member present, no byte range -> open tar + extractfile

    A reference names what the worker reads, with the worker's credentials. For rows from elsewhere,
    *uri_prefixes* limits the uris that are read (compared as text; a uri with ``..``, a character
    that is not printable or an fsspec chain is refused) and *max_bytes* limits the bytes read for one row (no read goes more than
    one byte past it, on a filesystem that honors byte ranges). A row outside a limit gets a
    ``materialize_error`` and no bytes. Both are off by default.
    """
    if isinstance(uri_prefixes, str):  # tuple("s3://b/") would be one-letter prefixes that allow nearly everything
        uri_prefixes = (uri_prefixes,)
    if uri_prefixes is not None:
        uri_prefixes = tuple(uri_prefixes)
        if not all(isinstance(prefix, str) and prefix for prefix in uri_prefixes):
            msg = f"uri_prefixes must be non-empty strings (an empty one allows every uri), got {uri_prefixes!r}"
            raise ValueError(msg)
    if max_bytes is not None and operator.index(max_bytes) < 0:  # index(): a float would lose rows without notice
        msg = f"max_bytes must not be negative, got {max_bytes}"
        raise ValueError(msg)
    df = task.with_parsed_source_ref_columns(prefix="_src_").reset_index(drop=True)
    if df.empty:
        return task

    image_mask = _build_image_mask(
        df,
        only_missing_binary=only_missing_binary,
        image_content_types=image_content_types,
    )
    if not image_mask.any():
        out = df.drop(columns=[c for c in _SRC_PARSE_COLS if c in df.columns])
        return _task_with_dataframe(task, out)

    binary_values, error_values = _init_materialization_buffers(df)
    storage_options = resolve_storage_options(task=task, io_kwargs=io_kwargs)
    _fill_materialized_bytes(
        df,
        image_mask,
        storage_options=storage_options,
        binary_values=binary_values,
        error_values=error_values,
        uri_prefixes=uri_prefixes,
        max_bytes=max_bytes,
    )

    out = df.drop(columns=[c for c in _SRC_PARSE_COLS if c in df.columns])
    out["binary_content"] = pd.Series(binary_values, dtype="object")
    out["materialize_error"] = pd.Series(error_values, dtype="object")
    return _task_with_dataframe(task, out)
