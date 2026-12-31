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

"""Tests for PDF input from ZIP and JSONL corpus files."""

from pathlib import Path

import pytest

from nemo_curator.stages.interleaved.pdf.nemotron_parse._pdf_source import (
    extract_pdf_from_jsonl,
    extract_pdf_from_zip,
    extract_pdfs_from_jsonl_batch,
    read_jsonl_entries,
    resolve_cc_pdf_zip_path,
)
from tests.stages.interleaved.pdf.nemotron_parse.utils import write_cc_pdf_zip, write_pdf_jsonl


class TestCCPDFZipHelpers:
    @pytest.mark.parametrize(
        ("name", "directory", "archive"),
        [("0001234.pdf", "0000-0999", "0001.zip"), ("5432100.pdf", "5000-5999", "5432.zip")],
    )
    def test_resolve_cc_pdf_zip_path(self, name: str, directory: str, archive: str):
        zip_path, member = resolve_cc_pdf_zip_path(name, "/data/zips")
        assert member == name
        assert Path(zip_path) == Path("/data/zips") / directory / archive

    def test_extract_pdf_from_zip(self, tmp_path: Path):
        write_cc_pdf_zip(tmp_path, b"%PDF-test-content")
        assert extract_pdf_from_zip("0001234.pdf", str(tmp_path)) == b"%PDF-test-content"

    def test_extract_missing_returns_none(self, tmp_path: Path):
        assert extract_pdf_from_zip("9999999.pdf", str(tmp_path)) is None


class TestExtractPdfFromJsonl:
    def test_byte_offset_path(self, tmp_path: Path):
        pdf_bytes = b"%PDF-fake-content"
        jsonl_file = tmp_path / "data.jsonl"
        write_pdf_jsonl(jsonl_file, [pdf_bytes])
        assert extract_pdf_from_jsonl(str(jsonl_file), byte_offset=0) == pdf_bytes

    def test_line_idx_path(self, tmp_path: Path):
        jsonl_file = tmp_path / "data.jsonl"
        write_pdf_jsonl(jsonl_file, [b"%PDF-line0", b"%PDF-line1"])
        assert extract_pdf_from_jsonl(str(jsonl_file), line_idx=1) == b"%PDF-line1"

    def test_neither_returns_none(self, tmp_path: Path):
        jsonl_file = tmp_path / "empty.jsonl"
        jsonl_file.write_bytes(b"")
        assert extract_pdf_from_jsonl(str(jsonl_file)) is None

    @pytest.mark.parametrize("line_idx", [None, 0])
    def test_bad_offset_returns_none(self, tmp_path: Path, line_idx: int | None):
        jsonl_file = tmp_path / "data.jsonl"
        write_pdf_jsonl(jsonl_file, [b"%PDF-x"])
        assert extract_pdf_from_jsonl(str(jsonl_file), line_idx=line_idx, byte_offset=99999) is None


class TestExtractPdfsFromJsonlBatch:
    def test_batch_extraction(self, tmp_path: Path):
        jsonl_file = tmp_path / "batch.jsonl"
        pdfs = [f"%PDF-{i}".encode() for i in range(3)]
        offsets = write_pdf_jsonl(jsonl_file, pdfs)
        result = extract_pdfs_from_jsonl_batch(str(jsonl_file), offsets)
        for off, pdf in zip(offsets, pdfs, strict=True):
            assert result[off] == pdf

    def test_missing_file_returns_none_for_all(self, tmp_path: Path):
        result = extract_pdfs_from_jsonl_batch(str(tmp_path / "nonexistent.jsonl"), [0, 100])
        assert result[0] is None
        assert result[100] is None

    def test_bad_offset_stored_as_none(self, tmp_path: Path):
        """An invalid offset within an existing file should store None, not raise."""
        pdf_bytes = b"%PDF-valid"
        jsonl_file = tmp_path / "data.jsonl"
        write_pdf_jsonl(jsonl_file, [pdf_bytes])
        offsets = [0, 99999]
        result = extract_pdfs_from_jsonl_batch(str(jsonl_file), offsets)
        assert result[0] == pdf_bytes
        assert result[99999] is None


def test_jsonl_entries_preserve_positions_across_sources(tmp_path: Path):
    for name, payload in (("a", b"A"), ("b", b"B")):
        write_pdf_jsonl(tmp_path / name, [payload])
    entries = [
        {"jsonl_file": "b", "byte_offset": 0},
        {"jsonl_file": "a", "line_idx": 0},
        {"jsonl_file": "missing", "byte_offset": 0},
        {"jsonl_file": "b", "byte_offset": 0},
        {"jsonl_file": "a", "byte_offset": 0},
    ]
    assert read_jsonl_entries(str(tmp_path), entries) == [b"B", b"A", None, b"B", b"A"]
