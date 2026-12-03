# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Overlap a page-budgeted PDF parent's rendering and served parsing, and render the next parent ahead."""

from __future__ import annotations

import asyncio
import contextlib
import pickle
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import PNG_METADATA_KEY, png_batch_provenance
from nemo_curator.tasks import FileGroupTask, InterleavedBatch

if TYPE_CHECKING:
    from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage
    from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage

_INPUT_BYTES = 32 * 1024**2
_HELD_BYTES = 256 * 1024**2
_RENDER_JOIN_SECONDS = 5
_Row = dict[str, Any]


def _page_key(row: _Row) -> tuple[str, str, int]:
    return row["document_id"], row["pdf_name"], row["page_number"]


class _InputCredit:
    """Rendered bytes one worker holds across its parents, from handoff through the parser call."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.input_bytes = 0


class _RangeBuffer:
    """One parent's render: a thread-to-event-loop handoff with credits held through the parser call."""

    def __init__(
        self, credit: _InputCredit, task: FileGroupTask, renderer: PDFPreprocessStage, previous: _RangeBuffer | None
    ) -> None:
        self.credit = credit
        self.condition = credit.condition
        self.task = task
        # A parent rendered ahead has no event loop until its requests may start.
        self.loop: asyncio.AbstractEventLoop | None = None
        self.ready = asyncio.Event()
        self.stopped = asyncio.Event()
        self.cancelled = threading.Event()
        self.pending: deque[tuple[_Row, int]] = deque()
        self.finished = False
        self.error: BaseException | None = None
        self.rendered: InterleavedBatch | None = None
        self.render_metrics: dict[str, float] = {}

        self.producer = threading.Thread(
            target=self._produce, args=(renderer, previous), name="curator-pdf-render", daemon=True
        )
        self.producer.start()

    def submit(self, rows: list[_Row]) -> None:
        for row in rows:
            payload = row.get("binary_content")
            if payload is not None and not isinstance(payload, bytes):
                msg = "Rendered page data must be immutable bytes"
                raise TypeError(msg)
            size = len(payload or b"")
            with self.condition:
                # One page larger than the credit may hold it alone.
                self.condition.wait_for(
                    lambda size=size: (
                        self.cancelled.is_set()
                        or not self.credit.input_bytes
                        or self.credit.input_bytes + size <= _INPUT_BYTES
                    )
                )
                if self.cancelled.is_set():
                    msg = "Render handoff cancelled"
                    raise RuntimeError(msg)
                self.pending.append((row, size))
                self.credit.input_bytes += size
            if self.loop is not None:
                self.loop.call_soon_threadsafe(self.ready.set)

    def _produce(self, renderer: PDFPreprocessStage, previous: _RangeBuffer | None) -> None:
        error = None
        try:
            if previous is not None:
                with self.condition:
                    self.condition.wait_for(lambda: previous.finished or self.cancelled.is_set())
            self.rendered = renderer._process(self.task, range_sink=self.submit, cancel_event=self.cancelled)
            # The next parent shares the renderer and can overwrite its metrics once we signal completion.
            self.render_metrics = renderer._consume_custom_metrics()
        except BaseException as exc:  # noqa: BLE001 - Deliver the producer's failure to its owning parent.
            error = exc
        with self.condition:
            self.error = error
            self.finished = True
            self.condition.notify_all()
        if self.loop is not None:
            # A blocked source read can finish after the cancelled parent exits.
            with contextlib.suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self.ready.set)

    async def receive(self) -> tuple[_Row, int] | None:
        while True:
            with self.condition:
                if self.error is not None:
                    raise self.error
                if self.pending:
                    return self.pending.popleft()
                if self.finished or self.cancelled.is_set():
                    return None
                self.ready.clear()
            await self.ready.wait()

    def release(self, size: int) -> None:
        with self.condition:
            self.credit.input_bytes -= size
            self.condition.notify_all()

    def cancel(self) -> None:
        with self.condition:
            self.cancelled.set()
            self.condition.notify_all()
        if self.loop is not None:
            with contextlib.suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self.stopped.set)
                self.loop.call_soon_threadsafe(self.ready.set)

    def stop(self) -> bool:
        """Return queued credit and report whether a blocked source read still owns the renderer."""
        self.cancel()
        self.producer.join(_RENDER_JOIN_SECONDS)
        with self.condition:
            self.credit.input_bytes -= sum(size for _, size in self.pending)
            self.pending.clear()
            self.condition.notify_all()
        return self.producer.is_alive()


class EarlyAdmissionStage(ProcessingStage[FileGroupTask, InterleavedBatch]):
    """Start serving complete render ranges while their siblings render.

    With ``stream_page_tasks`` on Ray Data, the worker receives its next task early
    and renders it while the current parent's last requests finish. Requests still
    belong to one parent at a time, and every held page shares one input credit.
    """

    name = "pdf_render_parse_overlap"

    def __init__(
        self, renderer: PDFPreprocessStage, inference: NemotronParseHTTPClientStage, *, stream_page_tasks: bool = False
    ) -> None:
        self.renderer = renderer
        self.inference = inference
        self.stream_page_tasks = stream_page_tasks

    def inputs(self) -> tuple[list[str], list[str]]:
        return self.renderer.inputs()

    def outputs(self) -> tuple[list[str], list[str]]:
        return self.inference.outputs()

    def ray_stage_spec(self) -> dict[str, Any]:
        spec = {"is_actor_stage": True}
        if self.stream_page_tasks:
            spec["task_lookahead"] = True
        return spec

    def setup(self, worker_metadata: dict | None = None) -> None:
        self._parent_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._credit = _InputCredit()
        self._renders: deque[_RangeBuffer] = deque()
        self._closed = False
        self.renderer.setup(worker_metadata)
        try:
            self.inference.setup(worker_metadata)
        except BaseException:
            self.renderer.teardown()
            raise

    def teardown(self) -> None:
        with self._state_lock:
            self._closed = True
            for buffer in self._renders:
                buffer.cancel()
        with self._parent_lock:
            # The active call has retired its buffer; only renders queued ahead remain.
            while self._renders:
                self._stop(self._renders[0])
            try:
                self.inference.teardown()
            finally:
                self.renderer.teardown()

    def lookahead(self, tasks: list[FileGroupTask]) -> None:
        """Queue the renders of a call that has reached the worker, in the order ``process`` will see them."""
        with self._state_lock:
            if self._closed:
                return
            started = []
            try:
                for task in tasks:
                    started.append(self._start(task))
            except BaseException:
                # This call will never reach process(). Retire only the renders it started.
                for buffer in started:
                    self._closed |= buffer.stop()
                    self._renders.remove(buffer)
                raise

    def process(self, task: FileGroupTask) -> InterleavedBatch:
        with self._parent_lock:
            return asyncio.run(self._process_parent(task))

    def _start(self, task: FileGroupTask) -> _RangeBuffer:
        """Render a parent once the render queued before it has finished. Call with the state lock held."""
        previous = self._renders[-1] if self._renders else None
        buffer = _RangeBuffer(self._credit, task, self.renderer, previous)
        self._renders.append(buffer)
        return buffer

    def _stop(self, buffer: _RangeBuffer) -> None:
        stuck = buffer.stop()
        with self._state_lock:
            self._closed |= stuck
            self._renders.remove(buffer)

    async def _process_parent(self, task: FileGroupTask) -> InterleavedBatch:
        chunks = task._metadata.get("pdf_page_chunks", {})
        expected = {
            (chunk["document_id"], name, page) for name, chunk in chunks.items() for page in chunk["page_indices"]
        }
        with self._state_lock:
            queued = list(self._renders)
        # A skipped call can leave older renders. Hold their place in the queue until each retires.
        for buffer in queued:
            if buffer.task is task:
                break
            self._stop(buffer)
        else:
            buffer = None
        try:
            if not expected:
                msg = "Overlapped rendering requires a page-budgeted PDF parent"
                raise ValueError(msg)
            with self._state_lock:
                if self._closed:
                    msg = "The render and parse worker is closed"
                    raise RuntimeError(msg)
                self.inference._check_parse_task(task._metadata)
                ahead_pages = 0 if buffer is None else len(buffer.pending)
                buffer = buffer or self._start(task)
                buffer.loop = asyncio.get_running_loop()
            started = time.perf_counter()
            parsed = await self._parse_available(buffer, expected)
        finally:
            if buffer is not None:
                self._stop(buffer)
        rendered = buffer.rendered
        if rendered is None or parsed.keys() != expected:
            msg = "Render handoff did not produce all physical pages in the parent"
            raise RuntimeError(msg)
        identities = rendered.to_pyarrow().select(["document_id", "pdf_name", "page_number"])
        renderer_order = [_page_key(row) for row in identities.to_pylist()]
        if len(renderer_order) != len(expected) or set(renderer_order) != expected:
            msg = "Rendered parent metadata disagrees with its admitted physical pages"
            raise RuntimeError(msg)
        rows = [parsed[key] for key in renderer_order]
        if self.renderer.reuse_encoded_images:
            rendered._metadata[PNG_METADATA_KEY] = png_batch_provenance(row.get("binary_content") for row in rows)
        result = self.inference._finish_parse_task(rendered, rows, started, includes_rendering=True)
        self._log_metrics(self.inference._consume_custom_metrics())
        self._log_metrics({f"render.{name}": value for name, value in buffer.render_metrics.items()})
        if self.stream_page_tasks:
            self._log_metrics({"render_ahead_pages": float(ahead_pages)})
        return result

    async def _parse_available(
        self, buffer: _RangeBuffer, expected: set[tuple[str, str, int]]
    ) -> dict[tuple[str, str, int], _Row]:
        parsed: dict[tuple[str, str, int], _Row] = {}
        held_bytes = 0
        reuse = self.renderer.reuse_encoded_images and self.inference.reuse_encoded_images

        async with self.inference._page_parser(settle_on_cancel=True) as parse_page:

            async def consume() -> None:
                nonlocal held_bytes
                while (entry := await buffer.receive()) is not None:
                    row, size = entry
                    try:
                        key = _page_key(row)
                        if key not in expected or key in parsed:
                            msg = f"Unexpected or duplicate physical page in render handoff: {key}"
                            raise ValueError(msg)
                        parsed[key] = row  # Reserve this physical page before another consumer can see it.
                        result = await parse_page(row, reuse)
                        held_bytes += len(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
                        if held_bytes > _HELD_BYTES:
                            msg = "Completed PDF parent exceeds the held-result byte allowance"
                            raise RuntimeError(msg)
                        parsed[key] = result
                    finally:
                        buffer.release(size)

            tasks = [
                asyncio.create_task(consume()) for _ in range(min(len(expected), self.inference.inference_batch_size))
            ]
            workers = asyncio.gather(*tasks)
            stopped = asyncio.create_task(buffer.stopped.wait())
            try:
                completed, _ = await asyncio.wait((workers, stopped), return_when=asyncio.FIRST_COMPLETED)
                if stopped in completed:
                    msg = "Render and parse worker cancelled"
                    raise RuntimeError(msg)
                await workers
            finally:
                for task in (*tasks, stopped):
                    task.cancel()
                await asyncio.gather(workers, *tasks, stopped, return_exceptions=True)
        return parsed
