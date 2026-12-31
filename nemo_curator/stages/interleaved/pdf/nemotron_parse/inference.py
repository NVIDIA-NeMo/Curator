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

"""HTTP inference stage for Nemotron-Parse 3.5."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from itertools import count
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
from loguru import logger
from openai import APIConnectionError, APIStatusError

from nemo_curator.models.client.llm_client import GenerationConfig
from nemo_curator.models.client.openai_client import AsyncOpenAIClient
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import _VERIFIED_BLANK
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import InterleavedBatch

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterable, Iterator

    from nemo_curator.backends.base import WorkerMetadata

# The served name in the model card's `vllm serve` command.
DEFAULT_MODEL_NAME = "nemotron-parse"
# Prompt and request settings from the model's own package (nemotron_parse.inference).
PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
DEFAULT_MAX_TOKENS = 8744

_NEMOTRON_PARSE_SAMPLING_PARAMS: dict[str, Any] = {
    "temperature": 0.2,
    "top_p": 1.0,
    "top_k": 50,
    "repetition_penalty": 1.05,
    "skip_special_tokens": False,
    "seed": 0,
}
_OPENAI_GENERATION_CONFIG_FIELDS = {"max_tokens", "seed", "temperature", "top_p"}
_PAGE_ERROR_STATUSES = {HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, HTTPStatus.TOO_MANY_REQUESTS}


def _nemotron_parse_server_generation_config(
    max_tokens: int, overrides: dict[str, Any] | None = None
) -> GenerationConfig:
    sampling_params = {**_NEMOTRON_PARSE_SAMPLING_PARAMS, "max_tokens": max_tokens, **(overrides or {})}
    config_params = {key: value for key, value in sampling_params.items() if key in _OPENAI_GENERATION_CONFIG_FIELDS}
    extra_body = {key: value for key, value in sampling_params.items() if key not in config_params}
    return GenerationConfig(**config_params, extra_kwargs={"extra_body": extra_body})


@dataclass
class _HTTPPageResult:
    text: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None
    materialize_error: str | None = None
    partial_reason: str | None = None

    @property
    def complete(self) -> bool:
        """Whether generation ended on its own, not at the token limit or a repetition stop."""
        return self.finish_reason in (None, "stop", "eos")

    def classify(self, *, recover_partial_pages: bool) -> None:
        """Record why a tracked page has no usable text, after its usage was counted."""
        if self.complete:
            if not self.text.strip():
                self.text = ""
                self.materialize_error = self.materialize_error or "empty_response"
            return
        reason = self.finish_reason
        if recover_partial_pages and reason in ("length", "repetition"):
            from nemo_curator.stages.interleaved.pdf.nemotron_parse._partial_recovery import recover

            self.text = recover(self.text, reason)
            if self.text:
                self.partial_reason = reason
                return
        self.text = ""
        self.materialize_error = reason if reason in ("length", "repetition") else "incomplete_generation"


class _RequestBudget:
    """FIFO page admission across the independent event loops of one Ray actor."""

    def __init__(self, capacity: int) -> None:
        self._available = capacity
        self._lock = threading.Lock()
        self._waiting: OrderedDict[asyncio.Event, asyncio.AbstractEventLoop] = OrderedDict()

    @contextlib.asynccontextmanager
    async def slot(self) -> AsyncGenerator[None, None]:
        """Hold a credit from before image preparation through the final HTTP attempt."""
        waiter = None
        with self._lock:
            if self._available:
                self._available -= 1
            else:
                waiter = asyncio.Event()
                self._waiting[waiter] = asyncio.get_running_loop()
        try:
            if waiter is not None:
                await waiter.wait()
            yield
        finally:
            with self._lock:
                # Cancellation can race with a handoff. Only a queued waiter has no credit to return.
                if waiter is None or self._waiting.pop(waiter, None) is None:
                    if self._waiting:
                        event, loop = self._waiting.popitem(last=False)
                        loop.call_soon_threadsafe(event.set)
                    else:
                        self._available += 1


@dataclass
class NemotronParseHTTPClientStage(ProcessingStage[InterleavedBatch, InterleavedBatch]):
    """Call Nemotron-Parse 3.5 through an OpenAI-compatible HTTP endpoint.

    ``model_name`` is the served name used in requests.
    ``inference_batch_size`` is the number of page requests each worker has in
    progress, including request preparation; tune it on the target hardware
    and corpus. With ``concurrent_tasks`` above 1, a Ray Data actor processes
    up to that many tasks at once, and they share its ``inference_batch_size``
    requests.
    ``sampling_params`` overrides request fields, for example a server-specific
    field such as vLLM's ``repetition_detection``.
    A page request that still fails after client retries raises the whole task,
    preventing partial document output. A page whose generation stops at the
    token limit or a repetition stop produces no rows and is counted in the
    ``num_incomplete_outputs`` metric.
    For batches from a tracking :class:`PDFPreprocessStage`, a failed page is
    recorded in ``materialize_error`` instead, and ``recover_partial_pages=True``
    keeps verified blocks from length or repetition stops with the stop in
    ``partial_reason``.
    """

    endpoint: str
    model_name: str = DEFAULT_MODEL_NAME
    request_timeout_s: float = 300.0
    max_retries: int = 3
    retry_base_delay_s: float = 1.0
    inference_batch_size: int = 64
    max_tokens: int = DEFAULT_MAX_TOKENS
    sampling_params: dict[str, Any] = field(default_factory=dict)
    recover_partial_pages: bool = False
    concurrent_tasks: int = 1
    _budget: _RequestBudget | None = field(default=None, init=False, repr=False, compare=False)
    name: str = "nemotron_parse_inference"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    def __post_init__(self) -> None:
        self.max_retries = max(0, int(self.max_retries))
        self.inference_batch_size = int(self.inference_batch_size)
        if self.inference_batch_size < 1:
            msg = "inference_batch_size must be at least 1"
            raise ValueError(msg)
        if type(self.concurrent_tasks) is not int or self.concurrent_tasks < 1:
            msg = "concurrent_tasks must be a positive integer"
            raise ValueError(msg)
        self._generation_config = _nemotron_parse_server_generation_config(self.max_tokens, self.sampling_params)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def ray_stage_spec(self) -> dict[str, Any]:
        if self.concurrent_tasks > 1:
            return {"is_actor_stage": True, "actor_concurrency": self.concurrent_tasks}
        return {"is_actor_stage": False}

    def setup(self, worker_metadata: WorkerMetadata | None = None) -> None:
        """Create the shared budget on the worker, after stage serialization."""
        super().setup(worker_metadata)
        if self.concurrent_tasks > 1:
            self._budget = _RequestBudget(self.inference_batch_size)

    async def _query_page(
        self,
        client: AsyncOpenAIClient,
        image_bytes: bytes,
        content_type: str,
        *,
        isolate_errors: bool = False,
    ) -> _HTTPPageResult:
        image_url = f"data:{content_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"
        try:
            response = await client.query_model_response(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }
                ],
                generation_config=self._generation_config,
            )
        except (APIConnectionError, APIStatusError, ConnectionError, TimeoutError) as exc:
            # Do not downgrade authentication, model or generation configuration errors.
            if not isolate_errors or (
                isinstance(exc, APIStatusError)
                and exc.status_code < HTTPStatus.INTERNAL_SERVER_ERROR
                and exc.status_code not in _PAGE_ERROR_STATUSES
            ):
                raise
            logger.warning("Nemotron-Parse page request failed after retries: {}", type(exc).__name__)
            return _HTTPPageResult(materialize_error="request_error")

        if isolate_errors and getattr(response, "error", None):
            return _HTTPPageResult(materialize_error="request_error")
        choice = response.choices[0] if response.choices else None
        content = getattr(getattr(choice, "message", None), "content", "") or ""
        if isolate_errors and not isinstance(content, str):
            return _HTTPPageResult(materialize_error="invalid_response")
        usage = response.usage
        return _HTTPPageResult(
            text=str(content),
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            finish_reason=getattr(choice, "finish_reason", None),
        )

    async def _query_pages(
        self, images: Iterable[tuple[bytes, str]], *, isolate_errors: bool = False, page_count: int | None = None
    ) -> list[_HTTPPageResult]:
        if self.concurrent_tasks > 1 and self._budget is None:
            msg = "Concurrent tasks require worker setup before inference"
            raise RuntimeError(msg)
        client = AsyncOpenAIClient(
            max_concurrent_requests=self.inference_batch_size,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay_s,
            api_key="unused",  # pragma: allowlist secret
            base_url=self.endpoint.rstrip("/"),
            timeout=self.request_timeout_s,
        )
        # The client's semaphore is acquired after base64 encoding, so admit pages before reading their bytes.
        remaining = enumerate(images)
        results: dict[int, _HTTPPageResult] = {}
        # Each iterator belongs to one event loop. Reserve work before waiting for a
        # credit so a finished task need not wait behind another task's last page.
        work = count() if page_count is None else iter(range(page_count))

        async def query() -> None:
            for _ in work:
                async with self._budget.slot() if self._budget else contextlib.nullcontext():
                    item = next(remaining, None)
                    if item is None:
                        return
                    index, (image_bytes, content_type) = item
                    results[index] = await self._query_page(
                        client, image_bytes, content_type, isolate_errors=isolate_errors
                    )
                    del item, image_bytes

        workers = self.inference_batch_size if page_count is None else min(self.inference_batch_size, page_count)
        pending = [asyncio.create_task(query()) for _ in range(workers)]
        try:
            await asyncio.gather(*pending)
        finally:
            for request in pending:
                request.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if hasattr(client, "client"):
                with contextlib.suppress(Exception):
                    await client.client.close()
        return [results[index] for index in range(len(results))]

    def _build_metrics(
        self,
        results: list[_HTTPPageResult],
        *,
        request_time_s: float,
        num_input_pages: int,
        num_valid_pages: int,
    ) -> dict[str, float]:
        return {
            "inference_server_request_time": request_time_s,
            "num_input_pages": float(num_input_pages),
            "num_valid_pages": float(num_valid_pages),
            "num_skipped_pages": float(num_input_pages - num_valid_pages),
            "total_prompt_tokens": float(sum(result.prompt_tokens for result in results)),
            "total_output_tokens": float(sum(result.output_tokens for result in results)),
            "total_output_chars": float(sum(len(result.text) for result in results)),
            "num_incomplete_outputs": float(sum(not result.complete for result in results)),
            "num_empty_outputs": float(sum(not result.text.strip() for result in results)),
        }

    def _page_images(
        self, task_df: pd.DataFrame, pages: list[_HTTPPageResult | None], *, tracked: bool
    ) -> Iterator[tuple[bytes, str]]:
        """Yield request images in row order; ``pages`` gets ``None`` for each yielded row."""
        for i in range(len(task_df)):
            # One row at a time, so only the admitted PNGs leave the Arrow-backed column.
            row = task_df.iloc[i].to_dict()
            if tracked and (row.get("materialize_error") or row.get("source_ref") == _VERIFIED_BLANK):
                pages.append(_HTTPPageResult(materialize_error=row.get("materialize_error")))
                continue
            raw_bytes = row.get("binary_content")
            try:
                image_bytes = bytes(raw_bytes) if raw_bytes is not None else b""
            except TypeError:
                image_bytes = b""
            if not image_bytes:
                pages.append(_HTTPPageResult(materialize_error="missing_image" if tracked else None))
                continue
            pages.append(None)
            yield image_bytes, str(row.get("content_type") or "image/png")

    def process(self, task: InterleavedBatch) -> InterleavedBatch | None:
        task_df = task.to_pandas()
        tracked = bool(task._metadata.get("track_pages"))
        pages: list[_HTTPPageResult | None] = []
        images: Iterable[tuple[bytes, str]] = self._page_images(task_df, pages, tracked=tracked)
        if not tracked:
            images = list(images)
            if not images:
                return None

        request_start = time.perf_counter()
        results = asyncio.run(self._query_pages(images, isolate_errors=tracked, page_count=len(task_df)))
        request_time_s = time.perf_counter() - request_start
        self._log_metrics(
            self._build_metrics(
                results,
                request_time_s=request_time_s,
                num_input_pages=len(pages),
                num_valid_pages=len(results),
            )
        )

        for result in results:
            if tracked:
                result.classify(recover_partial_pages=self.recover_partial_pages)
            elif not result.complete:
                # An incomplete page is mostly repeated text; drop it, as the model's own client does.
                result.text = ""
        result_iter = iter(results)
        ordered = [page if page is not None else next(result_iter) for page in pages]
        task_df["text_content"] = [page.text for page in ordered]
        if tracked:
            task_df["materialize_error"] = pd.array([page.materialize_error for page in ordered], dtype="string")
            task_df["partial_reason"] = pd.array([page.partial_reason for page in ordered], dtype="string")

        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=pa.Table.from_pandas(task_df, preserve_index=False),
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )
