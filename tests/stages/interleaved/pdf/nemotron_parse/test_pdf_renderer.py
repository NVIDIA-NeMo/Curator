# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise renderer reuse, fresh-process parity, and bounded process cleanup."""

from __future__ import annotations

import os
import signal
import socket
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import closing
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import cloudpickle
import pytest
from PIL import Image

from nemo_curator.stages.interleaved.pdf.nemotron_parse import _pdf_renderer
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import image_to_bytes
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from tests.stages.interleaved.pdf.nemotron_parse.utils import blank_pdf, stage_lifecycle

requires_posix = pytest.mark.skipif(os.name != "posix", reason="Reusable worker passes POSIX file descriptors")
RasterSignature = tuple[list[bytes | None], bool, int | None]
ActiveRenderer = tuple[Callable[..., RasterSignature], RasterSignature, _pdf_renderer.PersistentPdfRenderer]


@pytest.fixture
def _reusable_pdfium() -> None:
    if pytest.importorskip("pypdfium2").PYPDFIUM_INFO.tag not in _pdf_renderer._PDFIUM_RESET_VERSIONS:
        pytest.skip("Same-process PDFium reset is unavailable")


def _render(stage: PDFPreprocessStage, pdf: bytes, indexes: list[int] | None, **options) -> RasterSignature:
    pages, timed_out, page_count = stage._render_once(pdf, indexes, **options)
    return [None if page is None else image_to_bytes(page) for page in pages], timed_out, page_count


def _assert_reaped(pid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def _reset_checks(monkeypatch: pytest.MonkeyPatch, scope: ModuleType) -> tuple[list[str], Callable[[str], None]]:
    calls = []
    monkeypatch.setattr(scope, "destroy_lib", lambda: calls.append("destroy"))
    monkeypatch.setattr(scope, "init_lib", lambda: calls.append("init"))

    def assert_refused(reason: str) -> None:
        with pytest.raises(_pdf_renderer.RenderWorkerUnavailableError, match=reason):
            _pdf_renderer._reset_pdfium_library()
        assert not calls

    return calls, assert_refused


@pytest.fixture
def active_renderer(_reusable_pdfium: None) -> Iterator[ActiveRenderer]:
    """A known-good one-page render and its live worker for exercising process failures."""
    stage = PDFPreprocessStage(persistent_rendering=True, retain_failures=True, raster_max_size=(64, 64))
    render = partial(_render, stage, blank_pdf([(240, 330)]), [0])
    with stage_lifecycle(stage):
        before = render()
        assert before[0][0] is not None
        yield render, before, stage._persistent_renderer


@requires_posix
@pytest.mark.usefixtures("_reusable_pdfium")
def test_reused_worker_matches_fresh_rasters_after_valid_and_adverse_ranges() -> None:
    options = {"retain_failures": True, "raster_max_size": (160, 192)}
    fresh = PDFPreprocessStage(**options)
    persistent = PDFPreprocessStage(**options, persistent_rendering=True)
    wide = blank_pdf([(800, 200), (400, 800)])
    tall = blank_pdf([(220, 600), (380, 140), (270, 320)])
    inputs = [(wide, [1, 0]), (b"invalid PDF", None), (tall, [2, 99, 0]), (wide, [1, 0])]
    with stage_lifecycle(persistent):
        pids = set()
        for pdf, indexes in inputs:
            assert _render(persistent, pdf, indexes) == _render(fresh, pdf, indexes)
            pids.add(persistent._persistent_renderer.worker_pid)
        (worker_pid,) = pids
        assert worker_pid is not None
        assert worker_pid != os.getpid()
    _assert_reaped(worker_pid)


@requires_posix
@pytest.mark.parametrize("during_read", [False, True], ids=["idle-worker", "inflight-range"])
def test_reusable_worker_recovers_after_death_and_releases_oversized_fallback(
    active_renderer: ActiveRenderer, monkeypatch: pytest.MonkeyPatch, during_read: bool
) -> None:
    render, before, renderer = active_renderer
    helper = renderer._worker[0]
    if during_read:
        helper.send_signal(signal.SIGSTOP)
        read_count = _pdf_renderer._read_count

        def die_before_responding(*args: object) -> int:
            helper.kill()
            return read_count(*args)

        with monkeypatch.context() as inflight:
            inflight.setattr(_pdf_renderer, "_read_count", die_before_responding)
            assert render() == before
        assert renderer.worker_pid is None
    else:
        helper.kill()
        helper.wait(timeout=5)

    assert helper.returncode == -signal.SIGKILL
    assert render() == before
    second_pid = renderer.worker_pid
    assert second_pid not in (None, helper.pid)
    monkeypatch.setattr(_pdf_renderer, "_MAX_FRAME_BYTES", 1)
    assert render() == before
    assert renderer.worker_pid is None
    _assert_reaped(second_pid)


@requires_posix
@pytest.mark.usefixtures("_reusable_pdfium")
def test_reset_requires_supported_hooks_and_closed_pdfium_handles(monkeypatch: pytest.MonkeyPatch) -> None:
    from pypdfium2 import PdfDocument, _library_scope

    calls, assert_refused = _reset_checks(monkeypatch, _library_scope)
    with monkeypatch.context() as missing:
        missing.setattr(_library_scope, "init_lib", None)
        assert_refused("reset hooks are unavailable")
    with closing(PdfDocument.new()):
        assert_refused("Live PDFium handles")

    _pdf_renderer._reset_pdfium_library()
    assert calls == ["destroy", "init"]


@requires_posix
def test_reset_declines_an_unqualified_release_a_missing_tracker_and_a_live_font_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdfium = pytest.importorskip("pypdfium2")
    from pypdfium2 import _library_scope, internal, version

    _, assert_refused = _reset_checks(monkeypatch, _library_scope)
    monkeypatch.setattr(version, "PYPDFIUM_INFO", SimpleNamespace(tag="5.8.0"))
    assert_refused("not qualified")
    if not hasattr(pdfium, "PdfSysfontBase"):
        return

    from pypdfium2._helpers.sysfontinfo import _DefaultSysfontInfo

    # PyPDFium2 5.15.0 records a font handle under ObjectTracker[None] alone. An older
    # wrapper is held to the same rule so the check runs on every qualified release.
    # A build from source reports its origin in the version and keeps the release tag.
    monkeypatch.setattr(version, "PYPDFIUM_INFO", SimpleNamespace(tag="5.15.0", version="5.15.0:given"))
    font = pdfium.PdfSysfontBase()
    try:
        with monkeypatch.context() as untracked:
            untracked.delattr(internal, "ObjectTracker", raising=False)
            assert_refused("object tracker is unavailable")
        if not hasattr(internal, "ObjectTracker"):
            monkeypatch.setattr(internal, "ObjectTracker", {None: {weakref.ref(font)}}, raising=False)
        assert_refused("Live PDFium handles")
        assert _DefaultSysfontInfo._is_loaded
    finally:
        _DefaultSysfontInfo.close()


@requires_posix
@pytest.mark.parametrize("worker_release", [None, "5.8.0", "unqualified"])
def test_worker_reports_its_own_renderer_choice_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, worker_release: str | None
) -> None:
    pdfium = pytest.importorskip("pypdfium2")
    pdf = blank_pdf([(240, 330)])
    options = {"retain_failures": True, "raster_max_size": (64, 64)}
    render = partial(_render, pdf=pdf, indexes=[0])
    expected = render(PDFPreprocessStage(**options))
    built_on_driver = cloudpickle.dumps(PDFPreprocessStage(**options, persistent_rendering=True))
    if worker_release is not None:
        wheel = _pdf_renderer.distribution("pypdfium2")
        override = SimpleNamespace(version=worker_release, locate_file=wheel.locate_file)
        monkeypatch.setattr(_pdf_renderer, "distribution", lambda _name: override)
        monkeypatch.setattr(
            _pdf_renderer.PersistentPdfRenderer, "_start", lambda _self: pytest.fail("Unqualified helper started")
        )
    reused = worker_release is None and pdfium.PYPDFIUM_INFO.tag in _pdf_renderer._PDFIUM_RESET_VERSIONS
    stage = cloudpickle.loads(built_on_driver)
    caplog.clear()
    with stage_lifecycle(stage):
        for _ in range(2):
            assert render(stage) == expected
            assert (stage._persistent_renderer.worker_pid is not None) == reused
        (report,) = (record for record in caplog.records if record.getMessage().startswith("PDF rendering:"))
    message = report.getMessage()
    assert report.levelname == ("INFO" if reused else "WARNING")
    assert f"requested=persistent effective={'persistent' if reused else 'fresh'} " in message
    assert f"pypdfium2={worker_release or pdfium.PYPDFIUM_INFO.version} pdfium={pdfium.PDFIUM_INFO.tag}" in message
    assert ("reason=" in message) == (not reused)


@requires_posix
def test_cancelled_range_does_not_create_a_worker() -> None:
    stage = PDFPreprocessStage(persistent_rendering=True)
    event = threading.Event()
    event.set()
    with pytest.raises(_pdf_renderer.RenderCancelledError, match="cancelled"):
        stage._render_once(b"unused", [0], cancel_event=event)
    assert stage._persistent_renderer is None


@requires_posix
def test_cancellation_reaps_an_inflight_worker(active_renderer: ActiveRenderer) -> None:
    render, _, renderer = active_renderer
    event = threading.Event()
    worker_pid = renderer.worker_pid
    os.kill(worker_pid, signal.SIGSTOP)
    trigger = threading.Timer(0.2, event.set)
    trigger.start()
    try:
        with pytest.raises(_pdf_renderer.RenderCancelledError, match="cancelled"):
            render(timeout_s=5, cancel_event=event)
    finally:
        trigger.cancel()
        trigger.join()
    assert renderer.worker_pid is None
    _assert_reaped(worker_pid)


@requires_posix
def test_renderer_rejects_invalid_page_dimensions_before_reading_pixels() -> None:
    receiver, sender = socket.socketpair()
    with receiver, sender:
        sender.sendall(_pdf_renderer._COUNT.pack(1) + _pdf_renderer._DIMENSIONS.pack(0, 1, False))
        read = partial(_pdf_renderer._read_exact, receiver, deadline=time.monotonic() + 1)
        with pytest.raises(_pdf_renderer.RenderWorkerUnavailableError, match="invalid dimensions"):
            _pdf_renderer._read_pages(read, 1, (64, 64))


@requires_posix
@pytest.mark.parametrize("persistent", [False, True])
def test_recovery_marks_only_verified_blank_renders(persistent: bool) -> None:
    pytest.importorskip("pypdfium2")
    # PDF text rendering mode 3 draws invisible text on the second page.
    pdf = b"""%PDF-1.4
1 0 obj <</Type /Catalog /Pages 2 0 R>> endobj
2 0 obj <</Type /Pages /Count 2 /Kids [3 0 R 4 0 R] /MediaBox [0 0 100 100]>> endobj
3 0 obj <</Type /Page /Parent 2 0 R>> endobj
4 0 obj <</Type /Page /Parent 2 0 R /Resources <</Font <</F1 5 0 R>>>> /Contents 6 0 R>> endobj
5 0 obj <</Type /Font /Subtype /Type1 /BaseFont /Helvetica>> endobj
6 0 obj <<>> stream
BT /F1 12 Tf 3 Tr 10 20 Td (invisible text) Tj ET
endstream endobj
trailer <</Root 1 0 R>>
%%EOF"""
    stage = PDFPreprocessStage(retain_failures=True, persistent_rendering=persistent)
    stage._extraction_config = {"projection": {"page_recovery": "strict-v1"}}
    with stage_lifecycle(stage):
        images, timed_out, _ = stage._render_once(pdf, [0, 1])
        assert not timed_out
        assert all(image.getextrema() == ((255, 255),) * 3 for image in images)
        rows = [stage._page_row("doc", "doc.pdf", "", i, image) for i, image in enumerate(images)]
        assert rows[0]["source_ref"] == '{"verified_blank":true}'
        assert rows[1]["source_ref"] is None


class TestRenderPdfPages:
    def test_fits_large_page_to_single_pixel(self):
        pdf = blank_pdf([(5000, 8000)])
        (image,) = _pdf_renderer.render_pdf_pages(pdf, max_size=(1, 1))
        assert image.size == (1, 1)

    def test_keep_failed_preserves_physical_page_indexes(self, monkeypatch: pytest.MonkeyPatch):
        pdf = blank_pdf([(100, 100)] * 3)
        page = Image.new("RGB", (10, 10))
        monkeypatch.setattr(
            _pdf_renderer, "_render_page", lambda _doc, index, _scale, _size: None if index == 1 else page
        )
        assert _pdf_renderer.render_pdf_pages(pdf) == [page, page]
        assert _pdf_renderer.render_pdf_pages(pdf, keep_failed=True) == [page, None, page]

    def test_selected_page_indexes_preserve_requested_order(self):
        pdf = blank_pdf([(72, 72), (144, 72), (216, 72)])
        with patch.object(_pdf_renderer, "_render_page", wraps=_pdf_renderer._render_page) as render:
            pages = _pdf_renderer.render_pdf_pages(pdf, dpi=72, page_indices=[2, 0])
        assert [call.args[1] for call in render.call_args_list] == [2, 0]
        assert [page.size for page in pages] == [(216, 72), (72, 72)]

    def test_keep_failed_still_accepts_a_positional_argument(self, monkeypatch: pytest.MonkeyPatch):
        pdf = blank_pdf([(100, 100)])
        monkeypatch.setattr(_pdf_renderer, "_render_page", lambda *_args: None)
        assert _pdf_renderer.render_pdf_pages(pdf, 300, 50, (1664, 2048), True) == [None]
