# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rasterize PDFs with PDFium and isolate reusable renderer processes."""

from __future__ import annotations

import atexit
import contextlib
import gc
import json
import os
import pickle
import socket
import struct
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable
from functools import partial
from importlib.metadata import PackageNotFoundError, distribution
from typing import Any, NotRequired, TypedDict

from loguru import logger
from PIL import Image

DEFAULT_MAX_PAGES = 50
_CV2_INSTALL_HINT = (
    "opencv-python-headless is required for Nemotron-Parse PDF processing. Install with: pip install nemo_curator[cv2]"
)
DEFAULT_RASTER_MAX_SIZE = (1664, 2048)
_FRAME = struct.Struct("!Q")
_COUNT = struct.Struct("!q")
_DIMENSIONS = struct.Struct("!II?")
_MAX_FRAME_BYTES = 256 * 1024**2
_POLL_SECONDS = 0.1
_RGB_CHANNELS = 3
# Qualified PyPDFium2 releases, and whether the release also closes the live
# objects in its tracker when the library is destroyed.
_PDFIUM_RESET_VERSIONS = {"5.7.1": False, "5.15.0": True}


class RenderOptions(TypedDict):
    """Arguments shared by fresh and persistent calls to render_pdf_pages."""

    dpi: int
    max_pages: int
    max_size: tuple[int, int]
    keep_failed: bool
    page_indices: list[int] | None
    check_blank: NotRequired[bool]


RenderResult = tuple[list[Image.Image | None], bool, int | None]
_ReadBytes = Callable[[int], bytearray]


class RenderCancelledError(RuntimeError):
    """The owner cancelled a range before it could be delivered."""


class RenderWorkerUnavailableError(RuntimeError):
    """The worker cannot render this range through its bounded connection."""


def check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        msg = "PDF rendering was cancelled"
        raise RenderCancelledError(msg)


def _render_scale_to_fit(page: Any, base_scale: float, max_wh: tuple[int, int] | None) -> float:  # noqa: ANN401
    """Return the render scale capped so the output fits within max_wh pixels.

    Mirrors NeMo-Retriever's ``_compute_render_scale_to_fit``: uses the
    standard fit-to-box formula min(target_w/page_w, target_h/page_h).
    When max_wh is None the base_scale is returned unchanged.
    """
    if max_wh is None:
        return base_scale
    target_w, target_h = max_wh
    if target_w <= 0 or target_h <= 0:
        return base_scale
    page_w, page_h = float(page.get_width()), float(page.get_height())
    if page_w <= 0.0 or page_h <= 0.0:
        return base_scale
    fit_scale = min(target_w / page_w, target_h / page_h)
    return min(base_scale, fit_scale)


def _bitmap_to_rgb(bitmap: Any) -> Image.Image:  # noqa: ANN401
    """Convert a pypdfium2 bitmap to an RGB PIL image using OpenCV."""
    try:
        import cv2
    except ImportError as e:
        raise ImportError(_CV2_INSTALL_HINT) from e

    arr = bitmap.to_numpy().copy()
    mode = bitmap.mode
    if mode in {"BGRA", "BGRX"}:
        cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA, dst=arr)
        img = Image.fromarray(arr, "RGBA").convert("RGB")
    elif mode == "BGR":
        cv2.cvtColor(arr, cv2.COLOR_BGR2RGB, dst=arr)
        img = Image.fromarray(arr, "RGB")
    else:
        img = Image.fromarray(arr)
        if img.mode != "RGB":
            img = img.convert("RGB")
    return img


def _render_page(doc: Any, page_num: int, base_scale: float, max_size: tuple[int, int] | None) -> Image.Image | None:  # noqa: ANN401
    """Render a single PDF page; returns None on any error."""
    page = None
    bitmap = None
    try:
        page = doc[page_num]
        scale = _render_scale_to_fit(page, base_scale, max_size)
        bitmap = page.render(scale=scale)
        return _bitmap_to_rgb(bitmap)
    except Exception as e:  # noqa: BLE001
        # Log rather than swallow: a missing optional dependency (e.g. cv2) fails
        # here for every page, and the callers treat an empty render as "no pages",
        # so without this the whole pipeline silently produces zero output.
        logger.warning(f"Failed to render page {page_num}: {type(e).__name__}: {e}")
        return None
    finally:
        with contextlib.suppress(Exception):
            if bitmap is not None:
                bitmap.close()
        with contextlib.suppress(Exception):
            if page is not None:
                page.close()


def render_pdf_pages(  # noqa: PLR0913
    pdf_bytes: bytes,
    dpi: int = 300,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_size: tuple[int, int] | None = (1664, 2048),
    keep_failed: bool = False,
    *,
    page_indices: list[int] | None = None,
    check_blank: bool = False,
) -> list[Image.Image | None]:
    """Render PDF pages to PIL images using pypdfium2.

    Follows the same pattern as NeMo-Retriever to avoid two pdfium pitfalls:
    1. Explicitly close each page/bitmap after use so the weakref finalizer
       never fires (avoids SIGABRT in _close_impl during GC).
    2. Use ``bitmap.to_numpy().copy()`` + OpenCV for BGR->RGB conversion
       instead of pdfium's ``rev_byteorder`` flag, which triggers a
       non-thread-safe code path in CFX_AggDeviceDriver::GetDIBits().

    The render scale is capped per page via ``_render_scale_to_fit`` so that
    no rendered image exceeds ``max_size`` pixels (default: 1664x2048 =
    Nemotron-Parse processor size).  This bounds the bitmap size regardless of
    how large the PDF page dimensions are, eliminating decompression-bomb
    errors downstream and keeping render time predictable.

    With ``keep_failed``, a page that fails to render is returned as ``None``.
    When ``page_indices`` is unset, list indexes stay equal to physical page
    indexes. When it is set, results follow the requested order and callers
    retain the supplied indexes alongside them.
    """
    import pypdfium2 as pdfium

    images: list[Image.Image] = []
    doc = None
    try:
        doc = pdfium.PdfDocument(pdf_bytes)
        base_scale = dpi / 72.0
        indexes = range(min(len(doc), max_pages)) if page_indices is None else page_indices
        for page_num in indexes:
            img = _render_page(doc, page_num, base_scale, max_size)
            if check_blank and img is not None and img.getextrema() == ((255, 255),) * 3:
                # A white raster may still contain an invisible text layer.
                try:
                    with contextlib.closing(doc[page_num]) as page, contextlib.closing(page.get_textpage()) as layer:
                        img.info["verified_blank"] = layer.count_chars() == 0
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Could not verify blank PDF page {}: {}", page_num, exc)
            if img is not None or keep_failed:
                images.append(img)
    except Exception as e:  # noqa: BLE001
        # Encrypted and truncated PDFs fail here, in PdfDocument(). Callers treat
        # an empty render as "no pages", so without this the file is dropped with
        # no record of why.
        logger.warning(f"Failed to read PDF document: {type(e).__name__}: {e}")
    with contextlib.suppress(Exception):
        if doc is not None:
            doc.close()
    return images


def _transfer(
    sock: socket.socket,
    data: bytes | bytearray,
    *,
    send: bool = False,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    with memoryview(data) as chunk:
        offset = 0
        while offset < len(chunk):
            check_cancel(cancel_event)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                sock.settimeout(min(_POLL_SECONDS, remaining))
            try:
                count = sock.send(chunk[offset:]) if send else sock.recv_into(chunk[offset:])
            except TimeoutError:
                continue
            if count == 0:
                raise EOFError
            offset += count


def _read_exact(
    sock: socket.socket, size: int, deadline: float | None = None, cancel_event: threading.Event | None = None
) -> bytearray:
    data = bytearray(size)
    _transfer(sock, data, deadline=deadline, cancel_event=cancel_event)
    return data


def _read_frame(sock: socket.socket) -> bytearray:
    (size,) = _FRAME.unpack(_read_exact(sock, _FRAME.size))
    if size > _MAX_FRAME_BYTES:
        msg = "PDF renderer frame exceeds the transport limit"
        raise RenderWorkerUnavailableError(msg)
    return _read_exact(sock, size)


def _read_count(read: _ReadBytes) -> int:
    (count,) = _COUNT.unpack(read(_COUNT.size))
    if count < -1:
        msg = "Invalid PDF renderer count"
        raise RenderWorkerUnavailableError(msg)
    return count


def _read_pages(read: _ReadBytes, max_pages: int, max_size: tuple[int, int]) -> list[Image.Image | None]:
    count = _read_count(read)
    if not 0 <= count <= max_pages:
        msg = "PDF renderer page count exceeds the requested range or response limit"
        raise RenderWorkerUnavailableError(msg)
    pages: list[Image.Image | None] = []
    remaining = _MAX_FRAME_BYTES
    for _ in range(count):
        width, height, verified_blank = _DIMENSIONS.unpack(read(_DIMENSIONS.size))
        if not width and not height:
            pages.append(None)
            continue
        # PDFium rounds fitted dimensions up to a whole pixel.
        size = width * height * _RGB_CHANNELS
        if not (0 < width <= max_size[0] + 1 and 0 < height <= max_size[1] + 1 and size <= remaining):
            msg = "PDF renderer returned invalid dimensions or exceeded the response limit"
            raise RenderWorkerUnavailableError(msg)
        image = Image.frombytes("RGB", (width, height), bytes(read(size)))
        if verified_blank:
            image.info["verified_blank"] = True
        pages.append(image)
        remaining -= size
    return pages


def _send_pages(sock: socket.socket, pages: list[Image.Image | None]) -> None:
    # The response is raw RGB and fixed-width headers. The owner never unpickles
    # data sent by the process parsing the source PDF.
    images = [page for page in pages if page is not None]
    size = sum(page.width * page.height * _RGB_CHANNELS for page in images)
    if size > _MAX_FRAME_BYTES or any(page.mode != "RGB" for page in images):
        # Fall back to a fresh renderer for ranges outside the reuse limit.
        sock.sendall(_COUNT.pack(-1))
        return
    sock.sendall(_COUNT.pack(len(pages)))
    for page in pages:
        if page is None:
            sock.sendall(_DIMENSIONS.pack(0, 0, False))
        else:
            sock.sendall(_DIMENSIONS.pack(*page.size, bool(page.info.get("verified_blank"))))
            sock.sendall(page.tobytes())


def _owner_watch() -> None:
    # Only the owner holds the write end of stdin. EOF detects its death even
    # while the rendering thread is inside a native call.
    os.read(0, 1)
    os._exit(0)


def pdf_page_count(pdf: bytes) -> int:
    import pypdfium2 as pdfium

    with contextlib.closing(pdfium.PdfDocument(pdf)) as document:
        return len(document)


def _renderer_versions() -> tuple[str | None, str | None]:
    """Read the installed wrapper and native build without loading PDFium in the stage owner."""
    try:
        wheel = distribution("pypdfium2")
        wrapper = wheel.version
    except PackageNotFoundError:
        return None, None
    try:
        build = json.loads(wheel.locate_file("pypdfium2_raw/version.json").read_text())
        native = ".".join(str(build[field]) for field in ("major", "minor", "build", "patch"))
    except (OSError, ValueError, KeyError, TypeError):
        native = None
    return wrapper, native


def _has_live_pdfium_handles() -> bool:
    from pypdfium2 import internal
    from pypdfium2.version import PYPDFIUM_INFO

    # The helper asks the wrapper it loaded; package metadata would cost a path scan per range.
    # The tag matches that metadata, whereas the full version also names how the wrapper was built.
    tracks_objects = _PDFIUM_RESET_VERSIONS.get(PYPDFIUM_INFO.tag)
    if tracks_objects is None:
        msg = "The loaded PyPDFium2 release is not qualified for a renderer reset"
        raise RenderWorkerUnavailableError(msg)
    # In the qualified wrappers, every self-closing native handle registers a PDFium finalizer.
    registry = getattr(weakref.finalize, "_registry", None)
    if not isinstance(registry, dict):
        msg = "The PDFium finalizer registry is unavailable"
        raise RenderWorkerUnavailableError(msg)
    if any(getattr(info.func, "__module__", "").startswith("pypdfium2.") for info in tuple(registry.values())):
        return True
    if not tracks_objects:
        return False
    # The tracker also holds handles without a finalizer, such as system fonts under the None key.
    tracker = getattr(internal, "ObjectTracker", None)
    if not isinstance(tracker, dict):
        msg = "The PDFium object tracker is unavailable"
        raise RenderWorkerUnavailableError(msg)
    return any(ref() is not None for refs in tuple(tracker.values()) for ref in tuple(refs))


def _reset_pdfium_library() -> None:
    """Restore native renderer state in the isolated helper between ranges."""
    try:
        from pypdfium2._library_scope import destroy_lib, init_lib
    except ImportError as error:
        msg = "The PDFium reset hooks are unavailable"
        raise RenderWorkerUnavailableError(msg) from error
    if not callable(destroy_lib) or not callable(init_lib):
        msg = "The PDFium reset hooks are unavailable"
        raise RenderWorkerUnavailableError(msg)
    if _has_live_pdfium_handles():
        gc.collect()
        if _has_live_pdfium_handles():
            msg = "Live PDFium handles prevent a renderer reset"
            raise RenderWorkerUnavailableError(msg)
    destroy_lib()
    init_lib()


def _serve(sock_fd: int) -> None:
    threading.Thread(target=_owner_watch, daemon=True).start()
    with socket.socket(fileno=sock_fd) as sock:
        served = False
        while payload := _read_frame(sock):
            if served:
                _reset_pdfium_library()
            # The socket is inherited directly from our owner.
            pdf, options, count_pages = pickle.loads(payload)  # noqa: S301
            try:
                count = pdf_page_count(pdf) if count_pages else -1
            except Exception:  # noqa: BLE001
                sock.sendall(_COUNT.pack(-1))
                _send_pages(sock, [])
            else:
                sock.sendall(_COUNT.pack(count))
                _send_pages(sock, render_pdf_pages(pdf, **options))
            del payload, pdf
            served = True


class PersistentPdfRenderer:
    """Own one rendering subprocess for a stage and discard interrupted connections."""

    def __init__(self) -> None:
        self._worker: tuple[subprocess.Popen[bytes], socket.socket] | None = None
        self._lock = threading.Lock()
        self._failed_reap = False
        # A stage is built on the driver, so only its worker knows which renderer it gets.
        report = "PDF rendering: requested=persistent effective={} pypdfium2={} pdfium={}"
        versions = _renderer_versions()
        self._supports_reset = versions[0] in _PDFIUM_RESET_VERSIONS
        if self._supports_reset:
            logger.info(report, "persistent", *versions)
        else:
            reason = " reason=renderer reuse is qualified only for pypdfium2 " + ", ".join(_PDFIUM_RESET_VERSIONS)
            logger.warning(report + reason, "fresh", *versions)

    @property
    def worker_pid(self) -> int | None:
        return None if self._worker is None else self._worker[0].pid

    def _start(self) -> socket.socket:
        with contextlib.ExitStack() as rollback:
            parent, child = socket.socketpair()
            rollback.callback(parent.close)
            with child:
                process = subprocess.Popen(  # noqa: S603
                    [
                        sys.executable,
                        "-c",
                        "from nemo_curator.stages.interleaved.pdf.nemotron_parse._pdf_renderer import _main; _main()",
                        str(child.fileno()),
                    ],
                    pass_fds=(child.fileno(),),
                    stdin=subprocess.PIPE,
                )
            rollback.pop_all()  # The stage owns the parent socket after startup.
        self._worker = process, parent
        atexit.register(self.close)
        return parent

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        if self._worker is None:
            return
        process, sock = self._worker
        self._worker = None
        atexit.unregister(self.close)
        with contextlib.suppress(OSError):
            sock.close()
        with contextlib.suppress(OSError):
            if process.stdin is not None:
                process.stdin.close()
        try:
            process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired as error:
                self._failed_reap = True
                msg = "Owned PDF renderer failed to exit after termination"
                raise RuntimeError(msg) from error

    def render(
        self,
        pdf: bytes,
        options: RenderOptions,
        count_pages: bool,
        deadline: float,
        cancel_event: threading.Event | None,
    ) -> RenderResult:
        with self._lock:
            if self._failed_reap:
                msg = "PDF renderer is closed because a previous worker could not be reaped"
                raise RuntimeError(msg)
            check_cancel(cancel_event)
            if not self._supports_reset:
                msg = "This PyPDFium2 version requires a fresh renderer"
                raise RenderWorkerUnavailableError(msg)
            # Do not copy oversized input into a request the worker cannot accept.
            if len(pdf) > _MAX_FRAME_BYTES:
                msg = "PDF input exceeds the persistent renderer transport limit"
                raise RenderWorkerUnavailableError(msg)
            request = pickle.dumps((pdf, options, count_pages), protocol=pickle.HIGHEST_PROTOCOL)
            if len(request) > _MAX_FRAME_BYTES:
                msg = "PDF render request exceeds the persistent renderer transport limit"
                raise RenderWorkerUnavailableError(msg)

            count = None
            try:
                if self._worker is not None and self._worker[0].poll() is not None:
                    self._close()
                sock = self._start() if self._worker is None else self._worker[1]
                _transfer(sock, _FRAME.pack(len(request)), send=True, deadline=deadline, cancel_event=cancel_event)
                _transfer(sock, request, send=True, deadline=deadline, cancel_event=cancel_event)
                read = partial(_read_exact, sock, deadline=deadline, cancel_event=cancel_event)
                reported = _read_count(read)
                count = None if reported == -1 else reported
                indexes = options["page_indices"]
                max_pages = max(0, options["max_pages"]) if indexes is None else len(indexes)
                pages = _read_pages(read, max_pages, options["max_size"])
                check_cancel(cancel_event)
            except TimeoutError:
                self._close()
                return [], True, count
            except (OSError, EOFError) as error:
                self._close()
                msg = "PDF renderer exited before completing its response"
                raise RenderWorkerUnavailableError(msg) from error
            except BaseException:
                self._close()
                raise
            return pages, False, count


def _main() -> None:
    with contextlib.suppress(EOFError, BrokenPipeError, ConnectionResetError):
        _serve(int(sys.argv[1]))
