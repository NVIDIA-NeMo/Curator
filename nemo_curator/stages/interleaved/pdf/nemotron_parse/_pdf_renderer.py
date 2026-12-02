# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process isolation for the reusable PDF renderer."""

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
from importlib.metadata import PackageNotFoundError, distribution, version

from loguru import logger
from PIL import Image

from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import render_pdf_pages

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

RenderOptions = tuple[int, int, tuple[int, int], bool, list[int] | None, bool, bool]
RenderResult = tuple[list[Image.Image | None], bool, int | None]


class RenderCancelledError(RuntimeError):
    """The owner cancelled a range before it could be delivered."""


class RenderWorkerUnavailableError(RuntimeError):
    """The worker cannot render this range through its bounded connection."""


def check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        msg = "PDF rendering was cancelled"
        raise RenderCancelledError(msg)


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


def _read_frame(
    sock: socket.socket, deadline: float | None = None, cancel_event: threading.Event | None = None
) -> bytearray:
    header = bytearray(_FRAME.size)
    _transfer(sock, header, deadline=deadline, cancel_event=cancel_event)
    (size,) = _FRAME.unpack(header)
    if size > _MAX_FRAME_BYTES:
        msg = "PDF renderer frame exceeds the transport limit"
        raise RenderWorkerUnavailableError(msg)
    body = bytearray(size)
    _transfer(sock, body, deadline=deadline, cancel_event=cancel_event)
    return body


def _read_count(sock: socket.socket, deadline: float, cancel_event: threading.Event | None) -> int:
    header = bytearray(_COUNT.size)
    _transfer(sock, header, deadline=deadline, cancel_event=cancel_event)
    (count,) = _COUNT.unpack(header)
    if count < -1:
        msg = "Invalid PDF renderer count"
        raise RenderWorkerUnavailableError(msg)
    return count


def _read_pages(
    sock: socket.socket,
    deadline: float,
    cancel_event: threading.Event | None,
    max_pages: int,
    max_size: tuple[int, int],
) -> list[Image.Image | None]:
    count = _read_count(sock, deadline, cancel_event)
    if not 0 <= count <= max_pages:
        msg = "PDF renderer page count exceeds the requested range or response limit"
        raise RenderWorkerUnavailableError(msg)
    pages: list[Image.Image | None] = []
    remaining = _MAX_FRAME_BYTES
    header = bytearray(_DIMENSIONS.size)
    for _ in range(count):
        _transfer(sock, header, deadline=deadline, cancel_event=cancel_event)
        width, height, verified_blank = _DIMENSIONS.unpack(header)
        if not width and not height:
            pages.append(None)
            continue
        # PDFium rounds fitted dimensions up to a whole pixel.
        size = width * height * _RGB_CHANNELS
        if not (0 < width <= max_size[0] + 1 and 0 < height <= max_size[1] + 1 and size <= remaining):
            msg = "PDF renderer returned invalid dimensions or exceeded the response limit"
            raise RenderWorkerUnavailableError(msg)
        pixels = bytearray(size)
        _transfer(sock, pixels, deadline=deadline, cancel_event=cancel_event)
        image = Image.frombytes("RGB", (width, height), bytes(pixels))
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
        sock.sendall(
            _DIMENSIONS.pack(*page.size, bool(page.info.get("verified_blank")))
            if page is not None
            else _DIMENSIONS.pack(0, 0, False)
        )
        if page is not None:
            sock.sendall(page.tobytes())


def _owner_watch(read_fd: int) -> None:
    with os.fdopen(read_fd, "rb", buffering=0) as owner:
        # Only the parent holds the write end. EOF also detects abrupt actor exit
        # while the renderer is inside a native call, without a Linux PID API.
        owner.read(1)
    os._exit(0)


def pdf_page_count(pdf: bytes) -> int:
    import pypdfium2 as pdfium

    with contextlib.closing(pdfium.PdfDocument(pdf)) as document:
        return len(document)


def _wrapper_version() -> str | None:
    # Read package metadata without importing PDFium in the owning process.
    try:
        return version("pypdfium2")
    except PackageNotFoundError:
        return None


def _supports_pdfium_reset() -> bool:
    # The native reset and handle check depend on private wrapper internals.
    return _wrapper_version() in _PDFIUM_RESET_VERSIONS


def _native_pdfium_version() -> str | None:
    # The wheel records its PDFium build beside the bindings, whose import would load PDFium.
    try:
        build = json.loads(distribution("pypdfium2").locate_file("pypdfium2_raw/version.json").read_text())
        return ".".join(str(build[field]) for field in ("major", "minor", "build", "patch"))
    except (PackageNotFoundError, OSError, ValueError, KeyError, TypeError):
        return None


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


def _serve(sock_fd: int, owner_fd: int) -> None:
    threading.Thread(target=_owner_watch, args=(owner_fd,), daemon=True).start()
    with socket.socket(fileno=sock_fd) as sock:
        served = False
        while payload := _read_frame(sock):
            if served:
                _reset_pdfium_library()
            # The socket is inherited directly from our owner.
            pdf, options = pickle.loads(payload)  # noqa: S301
            dpi, max_pages, max_size, keep_failed, indexes, count_pages, check_blank = options
            count = None
            pages: list[Image.Image | None] = []
            try:
                if count_pages:
                    count = pdf_page_count(pdf)
            except Exception:  # noqa: BLE001
                sock.sendall(_COUNT.pack(-1))
            else:
                sock.sendall(_COUNT.pack(-1 if count is None else count))
                pages = render_pdf_pages(
                    pdf,
                    dpi=dpi,
                    max_pages=max_pages,
                    max_size=max_size,
                    keep_failed=keep_failed,
                    page_indices=indexes,
                    check_blank=check_blank,
                )
            _send_pages(sock, pages)
            del payload, pdf, pages
            served = True


class PersistentPdfRenderer:
    """Own one rendering subprocess for a stage and discard interrupted connections."""

    def __init__(self) -> None:
        self._worker: tuple[subprocess.Popen[bytes], socket.socket, int] | None = None
        self._lock = threading.Lock()
        self._failed_reap = False
        self._supports_reset = _supports_pdfium_reset()
        # A stage is built on the driver, so only its worker knows which renderer it gets.
        report = "PDF rendering: requested=persistent effective={} pypdfium2={} pdfium={}"
        versions = _wrapper_version(), _native_pdfium_version()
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
                read_fd, write_fd = os.pipe()
                rollback.callback(os.close, write_fd)
                try:
                    process = subprocess.Popen(  # noqa: S603
                        [
                            sys.executable,
                            "-c",
                            "from nemo_curator.stages.interleaved.pdf.nemotron_parse._pdf_renderer import _main; _main()",
                            str(child.fileno()),
                            str(read_fd),
                        ],
                        pass_fds=(child.fileno(), read_fd),
                        stdin=subprocess.DEVNULL,
                    )
                finally:
                    os.close(read_fd)
            rollback.pop_all()  # The stage owns the parent socket and liveness pipe after startup.
        self._worker = process, parent, write_fd
        atexit.register(self.close)
        return parent

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        if self._worker is None:
            return
        process, sock, write_fd = self._worker
        self._worker = None
        atexit.unregister(self.close)
        with contextlib.suppress(OSError):
            sock.close()
        with contextlib.suppress(OSError):
            os.close(write_fd)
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
        self, pdf: bytes, options: RenderOptions, deadline: float, cancel_event: threading.Event | None
    ) -> RenderResult:
        with self._lock:
            return self._render(pdf, options, deadline, cancel_event)

    def _render(
        self, pdf: bytes, options: RenderOptions, deadline: float, cancel_event: threading.Event | None
    ) -> RenderResult:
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
        request = pickle.dumps((pdf, options), protocol=pickle.HIGHEST_PROTOCOL)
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
            reported = _read_count(sock, deadline, cancel_event)
            count = None if reported == -1 else reported
            _, max_pages, max_size, _, indexes, _, _ = options
            max_pages = max(0, max_pages) if indexes is None else len(indexes)
            pages = _read_pages(sock, deadline, cancel_event, max_pages, max_size)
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
        _serve(int(sys.argv[1]), int(sys.argv[2]))
