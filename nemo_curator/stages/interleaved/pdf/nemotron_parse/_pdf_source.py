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

"""Read PDF payloads from ZIP archives and JSONL corpus files."""

from __future__ import annotations

import contextlib
import json
import os
import zipfile


def resolve_cc_pdf_zip_path(file_name: str, zip_base_dir: str) -> tuple[str, str]:
    """Map a CC-MAIN PDF filename to its zip archive path and member name.

    The CC-MAIN-2021-31-PDF-UNTRUNCATED dataset organises PDFs into zip
    archives using a two-level numeric grouping::

        <zip_base_dir>/0000-0999/0001.zip  → contains 0001000.pdf .. 0001999.pdf
        <zip_base_dir>/1000-1999/1234.zip  → contains 1234000.pdf .. 1234999.pdf

    Args:
        file_name: PDF filename (e.g. ``"0001234.pdf"``).
        zip_base_dir: Root directory containing the zip archive hierarchy.

    Returns:
        Tuple of (zip_path, member_name).
    """
    num = int(file_name.replace(".pdf", ""))
    zip_num = num // 1000
    group_start = (zip_num // 1000) * 1000
    group_end = group_start + 999
    return (
        os.path.join(zip_base_dir, f"{group_start:04d}-{group_end:04d}", f"{zip_num:04d}.zip"),
        file_name,
    )


def extract_pdf_from_zip(file_name: str, zip_base_dir: str) -> bytes | None:
    """Extract a PDF file from a CC-MAIN zip archive.

    Returns None if extraction fails.
    """
    try:
        zip_path, member = resolve_cc_pdf_zip_path(file_name, zip_base_dir)
    except ValueError:
        return None
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            return zf.read(member)
    except (OSError, KeyError, zipfile.BadZipFile):
        return None


def extract_pdf_from_jsonl(
    jsonl_file: str,
    line_idx: int | None = None,
    byte_offset: int | None = None,
) -> bytes | None:
    """Extract a base64-encoded PDF from a JSONL file.

    Used for GitHub-style PDF datasets where each line contains a JSON object
    with a ``content`` field holding a base64-encoded PDF.

    Prefer ``byte_offset`` (O(1) seek) over ``line_idx`` (O(N) linear scan).
    When both are absent, returns None.
    """
    import base64

    try:
        if byte_offset is not None:
            with open(jsonl_file, "rb") as f:
                f.seek(byte_offset)
                line = f.readline()
                record = json.loads(line)
                return base64.b64decode(record["content"])
        if line_idx is not None:
            with open(jsonl_file) as f:
                for i, line in enumerate(f):
                    if i == line_idx:
                        record = json.loads(line)
                        return base64.b64decode(record["content"])
    except Exception:  # noqa: BLE001
        return None
    return None


def extract_pdfs_from_jsonl_batch(
    jsonl_file: str,
    offsets: list[int],
) -> dict[int, bytes | None]:
    """Extract multiple PDFs from a JSONL file in a single file open.

    Opens the file once and seeks to each byte offset in sorted order.
    Returns a dict mapping byte_offset -> pdf_bytes (None on error).
    """
    import base64

    results: dict[int, bytes | None] = {}
    try:
        with open(jsonl_file, "rb") as f:
            for offset in sorted(offsets):
                result: bytes | None = None
                with contextlib.suppress(Exception):
                    f.seek(offset)
                    line = f.readline()
                    record = json.loads(line)
                    result = base64.b64decode(record["content"])
                results[offset] = result
    except OSError:
        for offset in offsets:
            results[offset] = None
    return results


def read_jsonl_entries(base_dir: str, entries: list[dict]) -> list[bytes | None]:
    """Read entries in manifest order, batching byte-offset reads per source file."""
    payloads: list[bytes | None] = [None] * len(entries)
    by_file: dict[str, list[tuple[int, int]]] = {}
    line_reads: list[tuple[int, str, int | None]] = []
    for index, entry in enumerate(entries):
        path = os.path.join(base_dir, entry["jsonl_file"])
        if "byte_offset" in entry:
            by_file.setdefault(path, []).append((index, entry["byte_offset"]))
        else:
            line_reads.append((index, path, entry.get("line_idx")))
    for path, locations in by_file.items():
        fetched = extract_pdfs_from_jsonl_batch(path, [offset for _, offset in locations])
        for index, offset in locations:
            payloads[index] = fetched.get(offset)
    for index, path, line in line_reads:
        payloads[index] = extract_pdf_from_jsonl(path, line_idx=line)
    return payloads
