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

"""Tests for Nemotron-Parse utility functions."""

from __future__ import annotations

import base64
import io
import json
import zipfile
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

from PIL import Image

from nemo_curator.stages.interleaved.pdf.nemotron_parse import utils
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import (
    build_interleaved_rows,
    crop_to_bbox,
    extract_pdf_from_jsonl,
    extract_pdf_from_zip,
    extract_pdfs_from_jsonl_batch,
    image_to_bytes,
    render_pdf_pages,
    resolve_cc_pdf_zip_path,
)
from tests.stages.interleaved.pdf.nemotron_parse.utils import blank_pdf


class TestCropToBbox:
    def test_none_bbox_returns_full_canvas(self):
        canvas = Image.new("RGB", (100, 100))
        result = crop_to_bbox(canvas, None, (100, 100))
        assert result is not None
        assert result.size == (100, 100)

    def test_valid_bbox_crops(self):
        canvas = Image.new("RGB", (100, 100), color="green")
        result = crop_to_bbox(canvas, [0.0, 0.0, 0.5, 0.5], (100, 100))
        assert result is not None
        assert result.size == (50, 50)

    def test_tiny_bbox_returns_none(self):
        canvas = Image.new("RGB", (100, 100))
        result = crop_to_bbox(canvas, [0.0, 0.0, 0.01, 0.01], (100, 100), min_crop_px=10)
        assert result is None


class TestImageToBytes:
    def test_roundtrip(self):
        img = Image.new("RGB", (10, 10), color="red")
        data = image_to_bytes(img)
        assert len(data) > 0
        restored = Image.open(io.BytesIO(data))
        assert restored.size == (10, 10)


class TestRenderPdfPages:
    def test_fits_large_page_to_single_pixel(self):
        pdf = blank_pdf([(5000, 8000)])
        (image,) = render_pdf_pages(pdf, max_size=(1, 1))
        assert image.size == (1, 1)

    def test_keep_failed_preserves_physical_page_indexes(self, monkeypatch: pytest.MonkeyPatch):
        pdf = blank_pdf([(100, 100)] * 3)
        page = Image.new("RGB", (10, 10))
        monkeypatch.setattr(utils, "_render_page", lambda _doc, index, _scale, _size: None if index == 1 else page)
        assert render_pdf_pages(pdf) == [page, page]
        assert render_pdf_pages(pdf, keep_failed=True) == [page, None, page]

    def test_selected_page_indexes_preserve_requested_order(self):
        pdf = blank_pdf([(72, 72), (144, 72), (216, 72)])
        with patch.object(utils, "_render_page", wraps=utils._render_page) as render:
            pages = render_pdf_pages(pdf, dpi=72, page_indices=[2, 0])
        assert [call.args[1] for call in render.call_args_list] == [2, 0]
        assert [page.size for page in pages] == [(216, 72), (72, 72)]

    def test_keep_failed_still_accepts_a_positional_argument(self, monkeypatch: pytest.MonkeyPatch):
        pdf = blank_pdf([(100, 100)])
        monkeypatch.setattr(utils, "_render_page", lambda *_args: None)
        assert render_pdf_pages(pdf, 300, 50, (1664, 2048), True) == [None]


class TestBuildInterleavedRows:
    def test_basic_output(self):
        img = Image.new("RGB", (100, 100), color="white")
        blocks = [{"class": "Text", "bbox": [0.0, 0.0, 1.0, 1.0], "content": "Hello"}]
        rows = build_interleaved_rows("s1", "http://example.com", "test.pdf", [img], [blocks])
        assert len(rows) >= 2
        assert rows[0]["modality"] == "metadata"
        assert rows[0]["sample_id"] == "s1"
        text_rows = [r for r in rows if r["modality"] == "text"]
        assert len(text_rows) == 1
        assert text_rows[0]["text_content"] == "Hello"

    def test_empty_pages(self):
        rows = build_interleaved_rows("s1", "http://example.com", "test.pdf", [], [])
        assert len(rows) == 1
        assert rows[0]["modality"] == "metadata"


class TestCCPDFZipHelpers:
    def test_resolve_cc_pdf_zip_path(self):
        zip_path, member = resolve_cc_pdf_zip_path("0001234.pdf", "/data/zips")
        assert member == "0001234.pdf"
        assert "0000-0999" in zip_path
        assert "0001.zip" in zip_path

    def test_resolve_higher_numbers(self):
        zip_path, member = resolve_cc_pdf_zip_path("5432100.pdf", "/data/zips")
        assert member == "5432100.pdf"
        assert "5000-5999" in zip_path
        assert "5432.zip" in zip_path

    def test_extract_pdf_from_zip(self, tmp_path: Path):
        zip_dir = tmp_path / "0000-0999"
        zip_dir.mkdir(parents=True)
        zip_path = zip_dir / "0001.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("0001234.pdf", b"%PDF-test-content")

        result = extract_pdf_from_zip("0001234.pdf", str(tmp_path))
        assert result == b"%PDF-test-content"

    def test_extract_missing_returns_none(self, tmp_path: Path):
        result = extract_pdf_from_zip("9999999.pdf", str(tmp_path))
        assert result is None


class TestExtractPdfFromJsonl:
    """Tests for extract_pdf_from_jsonl: byte_offset, line_idx, and neither paths."""

    def _make_jsonl_file(self, tmp_path: Path, pdf_bytes_list: list[bytes]) -> Path:
        lines = []
        for pdf_bytes in pdf_bytes_list:
            content = base64.b64encode(pdf_bytes).decode()
            lines.append(json.dumps({"content": content}) + "\n")
        jsonl_file = tmp_path / "data.jsonl"
        jsonl_file.write_bytes("".join(lines).encode())
        return jsonl_file

    def test_byte_offset_path(self, tmp_path: Path):
        pdf_bytes = b"%PDF-fake-content"
        jsonl_file = self._make_jsonl_file(tmp_path, [pdf_bytes])
        result = extract_pdf_from_jsonl(str(jsonl_file), byte_offset=0)
        assert result == pdf_bytes

    def test_line_idx_path(self, tmp_path: Path):
        pdf_bytes_0 = b"%PDF-line0"
        pdf_bytes_1 = b"%PDF-line1"
        jsonl_file = self._make_jsonl_file(tmp_path, [pdf_bytes_0, pdf_bytes_1])
        result = extract_pdf_from_jsonl(str(jsonl_file), line_idx=1)
        assert result == pdf_bytes_1

    def test_neither_returns_none(self, tmp_path: Path):
        jsonl_file = tmp_path / "empty.jsonl"
        jsonl_file.write_bytes(b"")
        result = extract_pdf_from_jsonl(str(jsonl_file))
        assert result is None

    def test_bad_offset_returns_none(self, tmp_path: Path):
        jsonl_file = self._make_jsonl_file(tmp_path, [b"%PDF-x"])
        # Seeking beyond end of file returns empty line, JSON decode fails
        result = extract_pdf_from_jsonl(str(jsonl_file), byte_offset=99999)
        assert result is None


class TestExtractPdfsFromJsonlBatch:
    """Tests for extract_pdfs_from_jsonl_batch."""

    def test_batch_extraction(self, tmp_path: Path):
        lines = []
        expected: dict[int, bytes] = {}
        offset = 0
        for i in range(3):
            pdf_bytes = f"%PDF-{i}".encode()
            content = base64.b64encode(pdf_bytes).decode()
            line = json.dumps({"content": content}) + "\n"
            expected[offset] = pdf_bytes
            offset += len(line.encode())
            lines.append(line)

        jsonl_file = tmp_path / "batch.jsonl"
        jsonl_file.write_bytes("".join(lines).encode())

        result = extract_pdfs_from_jsonl_batch(str(jsonl_file), list(expected.keys()))
        for off, pdf in expected.items():
            assert result[off] == pdf

    def test_missing_file_returns_none_for_all(self, tmp_path: Path):
        result = extract_pdfs_from_jsonl_batch(str(tmp_path / "nonexistent.jsonl"), [0, 100])
        assert result[0] is None
        assert result[100] is None

    def test_bad_offset_stored_as_none(self, tmp_path: Path):
        """An invalid offset within an existing file should store None, not raise."""
        pdf_bytes = b"%PDF-valid"
        content = base64.b64encode(pdf_bytes).decode()
        line = json.dumps({"content": content}) + "\n"
        jsonl_file = tmp_path / "data.jsonl"
        jsonl_file.write_bytes(line.encode())

        offsets = [0, 99999]
        result = extract_pdfs_from_jsonl_batch(str(jsonl_file), offsets)
        assert result[0] == pdf_bytes
        assert result[99999] is None


class TestBuildInterleavedRowsExtended:
    def test_table_element(self):
        with Image.new("RGB", (100, 100), color="white") as image:
            blocks = [
                {"class": "Table", "bbox": [0.0, 0.0, 1.0, 1.0], "content": "<table><tr><td>A</td></tr></table>"}
            ]
            rows = build_interleaved_rows("s1", "http://example.com", "test.pdf", [image], [blocks])
        assert rows[1]["modality"] == "table"
        assert rows[1]["content_type"] == "text/html"
        assert rows[1]["text_content"] == blocks[0]["content"]

    def test_picture_and_caption_keep_reading_order(self):
        with Image.new("RGB", (100, 100), color="white") as image:
            blocks = [
                {"class": "Text", "bbox": [0.0, 0.0, 1.0, 0.1], "content": "Intro"},
                {"class": "Picture", "bbox": [0.1, 0.2, 0.9, 0.5], "content": ""},
                {"class": "Caption", "bbox": [0.1, 0.55, 0.9, 0.6], "content": "Fig. 1"},
            ]
            rows = build_interleaved_rows("s1", "http://example.com", "test.pdf", [image], [blocks])
        assert [row["modality"] for row in rows] == ["metadata", "text", "image", "text"]
        assert rows[1]["text_content"] == "Intro"
        assert rows[2]["binary_content"]
        assert rows[3]["text_content"] == "Fig. 1"
