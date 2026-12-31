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

"""Physical page accounting across PDFium failures and blank-page verification."""

from __future__ import annotations

import io
import json
import os
import threading
from contextlib import closing
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from nemo_curator.stages.interleaved.pdf.nemotron_parse import NemotronParsePDFReader, preprocess
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.tasks import FileGroupTask

if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from pathlib import Path

pdfium = pytest.importorskip("pypdfium2")
pytest.importorskip("cv2")


@pytest.fixture
def pdf_dir(tmp_path: Path) -> str:
    """Make blank, invisible-text, visible-text, and trailing blank pages."""
    from pypdfium2 import raw

    with closing(pdfium.PdfDocument.new()) as doc:
        for position in range(4):
            with closing(doc.new_page(width=100, height=100)) as page:
                if position not in (1, 2):
                    continue
                text = pdfium.PdfObject(raw.FPDFPageObj_NewTextObj(doc, b"Helvetica", 12))
                assert raw.FPDFText_SetText(text, (raw.FPDF_WCHAR * 2)(ord("X"), 0))
                text.set_matrix(pdfium.PdfMatrix().translate(10, 10))
                if position == 1:
                    assert raw.FPDFTextObj_SetTextRenderMode(text, raw.FPDF_TEXTRENDERMODE_INVISIBLE)
                page.insert_obj(text)
                page.gen_content()
        doc.save(tmp_path / "test.pdf")
    return str(tmp_path)


def _task(**fields: object) -> FileGroupTask:
    return FileGroupTask(dataset_name="test", data=[json.dumps({"file_name": "test.pdf", **fields})])


def test_blank_requires_white_raster_and_empty_text_layer(pdf_dir: str) -> None:
    stage = PDFPreprocessStage(
        pdf_dir=pdf_dir, track_pages=True, verify_blank_pages=True, max_pages=3, max_size=(64, 128)
    )
    batch = stage.process(_task(num_pages=4))
    assert batch is not None
    rows = batch.to_pyarrow().to_pylist()
    assert [row["position"] for row in rows] == [0, 1, 2]
    assert [row["source_ref"] for row in rows] == ['{"verified_blank":true}', None, None]
    assert all(row["modality"] == "page_image" and row["materialize_error"] is None for row in rows)
    assert rows[0]["binary_content"] is None
    with Image.open(io.BytesIO(rows[1]["binary_content"])) as white:
        assert white.format == "PNG"
        assert white.size == (64, 64)
        assert white.getextrema() == ((255, 255),) * 3
    with Image.open(io.BytesIO(rows[2]["binary_content"])) as visible:
        assert visible.getextrema() != ((255, 255),) * 3


def test_tracking_preserves_stock_png_and_legacy_schema(pdf_dir: str) -> None:
    legacy = PDFPreprocessStage(pdf_dir=pdf_dir, max_pages=1).process(_task())
    tracked = PDFPreprocessStage(pdf_dir=pdf_dir, max_pages=1, track_pages=True).process(_task())
    assert legacy is not None
    assert tracked is not None
    assert "materialize_error" not in legacy.get_columns()
    assert tracked.to_pyarrow().to_pylist() == [{**legacy.to_pyarrow().to_pylist()[0], "materialize_error": None}]


def test_page_batches_keep_positions_and_verified_blanks(pdf_dir: str) -> None:
    """Both exact and trailing Arrow batches retain physical positions."""
    reader = NemotronParsePDFReader(
        manifest_path="test.jsonl",
        pdf_dir=pdf_dir,
        inference_server_endpoint="http://localhost/v1",
        track_pages=True,
        verify_blank_pages=True,
        inference_batch_size=2,
    )
    stage = reader.decompose()[1]
    assert isinstance(stage, PDFPreprocessStage)
    result = stage.process(_task())
    assert result is not None
    table = result.to_pyarrow()
    assert [len(chunk) for chunk in table["binary_content"].chunks] == [2, 2]
    assert table["position"].to_pylist() == [0, 1, 2, 3]
    assert table["source_ref"].to_pylist() == ['{"verified_blank":true}', None, None, '{"verified_blank":true}']
    trailing = PDFPreprocessStage(pdf_dir=pdf_dir, track_pages=True, max_pages=3, page_batch_size=2).process(_task())
    assert trailing is not None
    assert [len(chunk) for chunk in trailing.to_pyarrow()["binary_content"].chunks] == [2, 1]


def test_page_batch_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="page_batch_size"):
        PDFPreprocessStage(pdf_dir="/pdfs", page_batch_size=0)


def test_unavailable_text_layer_retains_png(pdf_dir: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(_page: object) -> None:
        raise RuntimeError

    monkeypatch.setattr(pdfium.PdfPage, "get_textpage", unavailable)
    stage = PDFPreprocessStage(pdf_dir=pdf_dir, max_pages=1, track_pages=True, verify_blank_pages=True)
    batch = stage.process(_task())
    assert batch is not None
    (row,) = batch.to_pyarrow().to_pylist()
    assert row["binary_content"]
    assert row["source_ref"] is None
    assert row["materialize_error"] is None


@pytest.mark.parametrize("fault", ["failed", "exited", "hung"])
def test_failed_middle_page_keeps_physical_suffix(pdf_dir: str, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    render = preprocess._render_page
    owner = os.getpid()

    def render_with_fault(
        doc: object, position: int, base_scale: float, max_size: tuple[int, int]
    ) -> Image.Image | None:
        if position != 1:
            return render(doc, position, base_scale, max_size)
        assert os.getpid() != owner
        if fault == "exited":
            os._exit(1)
        if fault == "hung":
            threading.Event().wait(timeout=10)
        return None

    monkeypatch.setattr(preprocess, "_render_page", render_with_fault)
    stage = PDFPreprocessStage(pdf_dir=pdf_dir, track_pages=True, max_pages=3, _RENDER_TIMEOUT_S=2)
    batch = stage.process(_task())
    assert batch is not None
    rows = batch.to_pyarrow().to_pylist()
    assert [row["position"] for row in rows] == [0, 1, 2]
    assert [row["materialize_error"] for row in rows] == [None, "PDF page rendering failed", None]
    assert rows[0]["binary_content"]
    with Image.open(io.BytesIO(rows[2]["binary_content"])) as visible:
        assert visible.getextrema() != ((255, 255),) * 3
    assert rows[1]["binary_content"] is None
    assert rows[1]["modality"] == "page_image"
    assert rows[1]["source_ref"] is None


@pytest.mark.parametrize("missing", [False, True])
def test_unreadable_pdf_requires_count_for_placeholders(tmp_path: Path, missing: bool) -> None:
    if not missing:
        (tmp_path / "test.pdf").write_bytes(b"broken PDF")
    stage = PDFPreprocessStage(pdf_dir=str(tmp_path), track_pages=True, max_pages=2)
    with pytest.raises(ValueError, match=r"test\.pdf.*num_pages"):
        stage.process(_task())
    batch = stage.process(_task(num_pages=4))
    assert batch is not None
    rows = batch.to_pyarrow().to_pylist()
    assert [row["position"] for row in rows] == [0, 1]
    assert all(row["binary_content"] is None and row["materialize_error"] for row in rows)


@pytest.mark.parametrize("count", [True, "4", 4.0, 0, -1])
def test_invalid_count_is_rejected(pdf_dir: str, count: object) -> None:
    stage = PDFPreprocessStage(pdf_dir=pdf_dir, max_pages=1, track_pages=True)
    with pytest.raises(ValueError, match="num_pages"):
        stage.process(_task(num_pages=count))


def test_stale_count_keeps_the_pages_of_the_actual_pdf(pdf_dir: str) -> None:
    batch = PDFPreprocessStage(pdf_dir=pdf_dir, track_pages=True).process(_task(num_pages=3))
    assert batch is not None
    assert batch.to_pyarrow()["position"].to_pylist() == [0, 1, 2, 3]


def test_page_range_renders_only_its_pages(pdf_dir: str) -> None:
    stage = PDFPreprocessStage(pdf_dir=pdf_dir, track_pages=True, verify_blank_pages=True)
    batch = stage.process(_task(num_pages=4, page_start=1, page_stop=3, selected_pages=4))
    assert batch is not None
    rows = batch.to_pyarrow().to_pylist()
    assert [row["position"] for row in rows] == [1, 2]
    assert all(row["binary_content"] and row["materialize_error"] is None for row in rows)


def test_page_range_fails_pages_past_a_shorter_pdf(pdf_dir: str) -> None:
    """The partition comes from the manifest count, so every page of the range keeps a row."""
    stage = PDFPreprocessStage(pdf_dir=pdf_dir, track_pages=True, max_pages=6)
    batch = stage.process(_task(num_pages=6, page_start=2, page_stop=6, selected_pages=6))
    assert batch is not None
    rows = batch.to_pyarrow().to_pylist()
    assert [row["position"] for row in rows] == [2, 3, 4, 5]
    assert [row["materialize_error"] is None for row in rows] == [True, True, False, False]


def test_page_range_requires_tracking(pdf_dir: str) -> None:
    with pytest.raises(ValueError, match="track_pages"):
        PDFPreprocessStage(pdf_dir=pdf_dir).process(_task(num_pages=4, page_start=0, page_stop=2, selected_pages=4))


def test_blank_verification_requires_tracking() -> None:
    with pytest.raises(ValueError, match="track_pages"):
        PDFPreprocessStage(pdf_dir="/pdfs", verify_blank_pages=True)


@pytest.mark.parametrize(("elapsed", "completed"), [(0.3, 4), (0.8, 3)])
def test_progress_has_a_bounded_budget(
    pdf_dir: str, monkeypatch: pytest.MonkeyPatch, elapsed: float, completed: int
) -> None:
    """Allow a progressing PDF past one timeout but not the total recovery budget."""
    clock = [0.0]
    receive = preprocess._receive

    def advance(reader: Connection, timeout: float) -> bytes | None:
        payload = receive(reader, timeout)
        if payload and payload.startswith(b"\x89PNG"):
            clock[0] += elapsed
            return payload if elapsed <= timeout else None
        return payload

    monkeypatch.setattr(preprocess, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(preprocess, "_receive", advance)
    stage = PDFPreprocessStage(pdf_dir=pdf_dir, track_pages=True, _RENDER_TIMEOUT_S=1)
    batch = stage.process(_task())
    assert batch is not None
    assert batch.to_pyarrow()["binary_content"].null_count == 4 - completed
