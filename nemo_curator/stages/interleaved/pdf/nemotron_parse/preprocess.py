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

"""CPU preprocess stage: extract PDFs and render pages to images."""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from itertools import chain, islice, repeat
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
from loguru import logger

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import (
    DEFAULT_MAX_PAGE_SIZE,
    DEFAULT_MAX_PAGES,
    _render_page,
    extract_pdf_from_jsonl,
    extract_pdf_from_zip,
    extract_pdfs_from_jsonl_batch,
    image_to_bytes,
    render_pdf_pages,
)
from nemo_curator.stages.interleaved.utils.schema import resolve_schema
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import FileGroupTask, InterleavedBatch

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator
    from multiprocessing.connection import Connection

    import pypdfium2 as pdfium

_VERIFIED_BLANK = '{"verified_blank":true}'
_MAX_RENDER_ATTEMPTS = 3
# All-placeholder batches must have the same column types as successful batches.
_PAGE_SCHEMA = resolve_schema(None, {"url": pa.string(), "pdf_name": pa.string()})


def _receive(reader: Connection, timeout: float) -> bytes | None:
    """Distinguish an interrupted child (None) from an ordinary failed page (empty bytes)."""
    try:
        return reader.recv_bytes() if timeout > 0 and reader.poll(timeout) else None
    except (EOFError, OSError):
        return None


def _empty_text_layer(doc: pdfium.PdfDocument, position: int) -> bool:
    """A white raster alone cannot rule out invisible text."""
    try:
        with closing(doc[position]) as page, closing(page.get_textpage()) as layer:
            return layer.count_chars() == 0
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not verify blank PDF page {}: {}", position, exc)
        return False


@dataclass
class PDFPreprocessStage(ProcessingStage[FileGroupTask, InterleavedBatch]):
    """CPU stage: extract PDFs and render pages to images.

    Each entry in the input ``FileGroupTask.data`` is a JSON string with at
    minimum a ``file_name`` key and optionally a ``url`` key.

    PDF bytes are obtained in one of three ways:

    - **Zip archive mode** (``zip_base_dir`` is set): PDFs are extracted from
      CC-MAIN-style zip archives using :func:`extract_pdf_from_zip`.
    - **Directory mode** (``pdf_dir`` is set): PDFs are read directly from
      ``<pdf_dir>/<file_name>``.
    - **JSONL mode** (``jsonl_base_dir`` is set): PDFs are decoded from
      base64 ``content`` fields in JSONL files (e.g. GitHub PDF datasets).
      Entries must include ``jsonl_file`` and either ``byte_offset`` (preferred,
      O(1) seek) or ``line_idx`` (legacy, O(N) scan).

    Produces an :class:`InterleavedBatch` with one row per page, where
    ``binary_content`` holds the PNG-encoded page image and ``text_content``
    is empty (to be filled by the inference stage).

    Parameters
    ----------
    zip_base_dir
        Root of CC-MAIN zip archive hierarchy.
    pdf_dir
        Directory containing loose PDF files.
    jsonl_base_dir
        Root directory for JSONL-based PDF datasets (e.g. GitHub PDFs).
    dpi
        Resolution for PDF page rendering.
    max_pages
        Maximum number of pages to render per PDF.
    max_size
        ``(width, height)`` box each rendered page must fit in.
    track_pages
        Keep one row per physical page, with failures in ``materialize_error``.
        An optional positive ``num_pages`` in the manifest supplies the count for unreadable PDFs.
        Required for entries with a ``page_start``/``page_stop`` range, which render only that range
        and keep one row per page of it.
    verify_blank_pages
        When tracking, mark white pages with an empty PDF text layer instead of emitting a PNG.
    page_batch_size
        When tracking, maximum pages held as Python objects before they are moved to Arrow.
    """

    zip_base_dir: str | None = None
    pdf_dir: str | None = None
    jsonl_base_dir: str | None = None
    dpi: int = 300
    max_pages: int = 50
    max_size: tuple[int, int] = DEFAULT_MAX_PAGE_SIZE
    track_pages: bool = False
    verify_blank_pages: bool = False
    page_batch_size: int = DEFAULT_MAX_PAGES
    name: str = "pdf_preprocess"
    resources: Resources = field(default_factory=lambda: Resources(cpus=2.0))

    def __post_init__(self) -> None:
        if self.verify_blank_pages and not self.track_pages:
            msg = "verify_blank_pages requires track_pages"
            raise ValueError(msg)
        if self.page_batch_size < 1:
            msg = "page_batch_size must be at least 1"
            raise ValueError(msg)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def _get_pdf_bytes(self, file_name: str, entry: dict | None = None) -> bytes | None:
        if self.zip_base_dir is not None:
            return extract_pdf_from_zip(file_name, self.zip_base_dir)
        if self.jsonl_base_dir is not None and entry is not None:
            jsonl_file = os.path.join(self.jsonl_base_dir, entry["jsonl_file"])
            return extract_pdf_from_jsonl(
                jsonl_file,
                line_idx=entry.get("line_idx"),
                byte_offset=entry.get("byte_offset"),
            )
        if self.pdf_dir is not None:
            path = os.path.join(self.pdf_dir, file_name)
            try:
                with open(path, "rb") as f:
                    return f.read()
            except OSError:
                return None
        msg = "One of zip_base_dir, pdf_dir, or jsonl_base_dir must be set"
        raise ValueError(msg)

    def _batch_fetch_jsonl(self, entries: list[dict]) -> dict[str, bytes | None]:
        """Fetch PDF bytes for all JSONL-mode entries using one file open per JSONL.

        Groups entries by jsonl_file, then calls extract_pdfs_from_jsonl_batch so
        each source file is opened exactly once.  Entries without byte_offset fall
        back to the single-entry path.

        Returns a dict mapping entry index (position in `entries`) -> pdf_bytes.
        """
        # Separate entries that have byte_offset (fast path) from those that don't
        by_file: dict[str, list[tuple[int, int]]] = {}  # jsonl_path -> [(idx, offset)]
        fallback: list[int] = []  # indices needing line_idx scan

        for idx, entry in enumerate(entries):
            if "byte_offset" in entry:
                jsonl_path = os.path.join(self.jsonl_base_dir, entry["jsonl_file"])
                by_file.setdefault(jsonl_path, []).append((idx, entry["byte_offset"]))
            else:
                fallback.append(idx)

        results: dict[int, bytes | None] = {}

        # Batch path: one file open per JSONL file
        for jsonl_path, idx_offset_pairs in by_file.items():
            offsets = [offset for _, offset in idx_offset_pairs]
            fetched = extract_pdfs_from_jsonl_batch(jsonl_path, offsets)
            for idx, offset in idx_offset_pairs:
                results[idx] = fetched.get(offset)

        # Fallback: legacy line_idx scan (one open per entry)
        for idx in fallback:
            entry = entries[idx]
            jsonl_path = os.path.join(self.jsonl_base_dir, entry["jsonl_file"])
            results[idx] = extract_pdf_from_jsonl(jsonl_path, line_idx=entry.get("line_idx"))

        return results

    _RENDER_TIMEOUT_S: int = 60  # hard limit per PDF render; kills hung C-extension

    def _render_with_timeout(self, pdf_bytes: bytes, file_name: str) -> list[bytes]:
        """Render PDF pages to PNG bytes with a process-based timeout.

        SIGALRM cannot be used here because Xenna runs stage workers in non-main
        threads and signal.signal() is restricted to the main thread.  Instead we
        fork a child process (inheriting pdf_bytes via copy-on-write) and kill it
        if it exceeds the timeout, which reliably escapes any C-extension hang.
        """
        dpi = self.dpi
        max_pages = self.max_pages
        max_size = self.max_size

        ctx = multiprocessing.get_context("fork")
        result_q: multiprocessing.Queue = ctx.Queue()

        def _worker() -> None:
            try:
                pages = render_pdf_pages(pdf_bytes, dpi=dpi, max_pages=max_pages, max_size=max_size)
                # Encode before the pipe: PNG is ~10x smaller than raw RGB, and level 1
                # takes under half of the default level's time for the same size on pages.
                result_q.put([image_to_bytes(page, compress_level=1) for page in pages])
            except Exception:  # noqa: BLE001
                result_q.put([])

        proc = ctx.Process(target=_worker)
        proc.start()
        # Drain the queue BEFORE joining. If we join first, the child can
        # deadlock: after result_q.put(pages) the internal feeder thread must
        # flush all serialized data through the OS pipe; with 50 pages at
        # 300 DPI the pipe fills up and the feeder stalls until the parent
        # reads. Since the parent is blocked in join(), neither side makes
        # progress and the 60 s timeout fires on a perfectly valid render.
        try:
            pages = result_q.get(timeout=self._RENDER_TIMEOUT_S)
        except Exception:  # noqa: BLE001
            pages = []
        proc.join(timeout=2)
        if proc.is_alive():
            proc.kill()
            proc.join()
            if not pages:
                logger.warning(f"Render timed out ({self._RENDER_TIMEOUT_S}s) for {file_name}, skipping")
                return []
            logger.debug(f"Forcibly cleaned up render process for {file_name} (result was obtained)")
        return pages

    @contextmanager
    def _render_stream(self, pdf_bytes: bytes, start: int, stop: int) -> Generator[Connection, None, None]:
        """Send the physical count before any risky render, then one result per position."""
        ctx = multiprocessing.get_context("fork")
        reader, writer = ctx.Pipe(duplex=False)

        def _worker() -> None:
            import pypdfium2 as pdfium

            try:
                with closing(pdfium.PdfDocument(pdf_bytes)) as doc:
                    count = len(doc)
                    writer.send_bytes(str(count).encode())
                    for position in range(start, min(count, stop)):
                        image = _render_page(doc, position, self.dpi / 72.0, self.max_size)
                        if image is None:
                            writer.send_bytes(b"")
                        elif (
                            self.verify_blank_pages
                            and image.getextrema() == ((255, 255),) * 3
                            and _empty_text_layer(doc, position)
                        ):
                            writer.send_bytes(_VERIFIED_BLANK.encode())
                        else:
                            writer.send_bytes(image_to_bytes(image, compress_level=1))
            except Exception as exc:  # noqa: BLE001
                logger.warning("PDF rendering interrupted: {}", exc)

        proc = ctx.Process(target=_worker)
        with reader, writer:
            proc.start()
            writer.close()
            try:
                yield reader
            finally:
                proc.join(timeout=0.1)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=2)
                    if proc.is_alive():
                        msg = "PDF renderer did not exit after termination"
                        raise RuntimeError(msg)

    def _render_tracked(
        self, pdf_bytes: bytes | None, file_name: str, num_pages: int | None, pages: range
    ) -> Generator[bytes | None, None, None]:
        """Keep completed PNGs and resume after a stalled or crashed page within one deadline per range."""
        delivered = pages.start
        # PNG encoding is inside the child. Bound stalls separately so a long PDF
        # that keeps delivering pages can use the remaining recovery budget.
        deadline = time.monotonic() + _MAX_RENDER_ATTEMPTS * self._RENDER_TIMEOUT_S

        def remaining() -> float:
            return min(self._RENDER_TIMEOUT_S, deadline - time.monotonic())

        for _ in range(_MAX_RENDER_ATTEMPTS):
            if not pdf_bytes or remaining() <= 0:
                break
            with self._render_stream(pdf_bytes, delivered, pages.stop) as reader:
                count = _receive(reader, remaining())
                if not count:
                    break
                actual = int(count)
                if num_pages is not None and actual != num_pages:
                    logger.warning("Stale num_pages for {}: manifest={}, actual={}", file_name, num_pages, actual)
                num_pages = actual
                limit = min(actual, pages.stop)
                for position in range(delivered, limit):
                    payload = _receive(reader, remaining())
                    delivered += 1
                    yield payload or None
                    if payload is None:
                        logger.warning("PDF renderer stopped on {} page {}", file_name, position)
                        break
                if delivered >= limit:
                    break

        if not num_pages:
            msg = f"Cannot determine page count for {file_name}; provide num_pages in the manifest"
            raise ValueError(msg)
        yield from repeat(None, min(num_pages, pages.stop) - delivered)

    def _page_contents(
        self, pdf_bytes: bytes | None, entry: dict, pages: range
    ) -> Iterator[dict[str, bytes | str | None]]:
        file_name = entry["file_name"]
        ranged = "page_start" in entry
        if self.track_pages:
            num_pages = entry.get("num_pages")
            if num_pages is not None and (type(num_pages) is not int or num_pages <= 0):
                msg = f"num_pages for {file_name} must be a positive integer"
                raise ValueError(msg)
            rendered = self._render_tracked(pdf_bytes, file_name, num_pages, pages)
            # The merge expects every partitioned page, even past the end of a shorter PDF.
            payloads = islice(chain(rendered, repeat(None)), len(pages)) if ranged else rendered
            with closing(rendered):
                for payload in payloads:
                    blank = payload == _VERIFIED_BLANK.encode()
                    yield {
                        "binary_content": None if blank else payload,
                        "source_ref": _VERIFIED_BLANK if blank else None,
                        "materialize_error": "PDF page rendering failed" if payload is None else None,
                    }
            return

        if ranged:
            msg = "Page ranges from pages_per_task require track_pages"
            raise ValueError(msg)
        if pdf_bytes is None:
            logger.warning(f"Could not read PDF: {file_name}")
            return
        page_images = self._render_with_timeout(pdf_bytes, file_name)
        if not page_images:
            logger.warning(f"No pages rendered from {file_name}; skipping")
            return
        logger.debug(f"Rendered {file_name}: {len(page_images)} pages")
        for page_png in page_images:
            yield {"binary_content": page_png, "source_ref": None}

    def process(self, task: FileGroupTask) -> InterleavedBatch | None:
        rows: list[dict[str, Any]] = []
        batches: list[pa.RecordBatch] = []

        parsed: list[dict] = [json.loads(e) for e in task.data]

        # Pre-fetch all JSONL PDFs in batch (one file open per source JSONL)
        jsonl_bytes: dict[int, bytes | None] | None = None
        if self.jsonl_base_dir is not None:
            jsonl_bytes = self._batch_fetch_jsonl(parsed)

        for idx, entry in enumerate(parsed):
            file_name = entry["file_name"]
            url = entry.get("url", "")
            sample_id = file_name.rsplit(".", 1)[0]

            if jsonl_bytes is not None:
                pdf_bytes = jsonl_bytes.get(idx)
            else:
                pdf_bytes = self._get_pdf_bytes(file_name, entry=entry)

            pages = range(entry.get("page_start", 0), entry.get("page_stop", self.max_pages))
            for page_num, content in enumerate(self._page_contents(pdf_bytes, entry, pages), start=pages.start):
                rows.append(
                    {
                        "sample_id": sample_id,
                        "position": page_num,
                        "modality": "page_image",
                        "content_type": "image/png",
                        "text_content": "",
                        **content,
                        "url": url,
                        "pdf_name": file_name,
                    }
                )
                if self.track_pages and len(rows) == self.page_batch_size:
                    batches.append(pa.RecordBatch.from_pylist(rows, schema=_PAGE_SCHEMA))
                    rows.clear()

        if not rows and not batches:
            return None

        if not self.track_pages:
            return InterleavedBatch(
                dataset_name=task.dataset_name,
                data=pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False),
                _metadata=task._metadata,
                _stage_perf=task._stage_perf,
            )
        if rows:
            batches.append(pa.RecordBatch.from_pylist(rows, schema=_PAGE_SCHEMA))
        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=pa.Table.from_batches(batches),
            _metadata={**task._metadata, "track_pages": True},
            _stage_perf=task._stage_perf,
        )
