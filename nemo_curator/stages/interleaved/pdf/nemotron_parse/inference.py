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

"""In-process and HTTP inference stages for Nemotron-Parse."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import io
import json
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from loguru import logger
from PIL import Image

from nemo_curator.models.client.llm_client import GenerationConfig
from nemo_curator.models.client.openai_client import AsyncOpenAIClient
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import (
    PNG_METADATA_KEY,
    has_png_batch_provenance,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    ExtractionConfigMismatchError,
    check_task_extraction_identity,
    parser_package_identity,
    validate_boolean_flags,
    validate_extraction_config,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import image_to_bytes
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import InterleavedBatch

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable


DEFAULT_MODEL_PATH = "nvidia/Nemotron-3.5-Parse"
DEFAULT_MAX_TOKENS = 8192
_RECOMMENDED_HTTP_CONCURRENCY = 32
_PENDING_RANGE_BYTES = 256 * 1024**2
_OPENAI_GENERATION_CONFIG_FIELDS = {"max_tokens", "seed", "temperature", "top_p"}


@dataclass
class _ActiveParseRequests:
    tasks: set[asyncio.Task] = field(default_factory=set)
    closed: bool = False

    def cancel(self) -> None:
        # New requests and active HTTP retries for this parser share its cancellation scope.
        if not self.closed:
            self.closed = True
            for request in self.tasks:
                request.cancel()

    async def wait_for_parser(self, work: asyncio.Future) -> dict[str, Any]:
        try:
            # Cancelling an asyncio waiter cannot stop a parser thread.
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            self.cancel()
            # Keep the request slot and the caller's PNG credit until the thread exits.
            while not work.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait((work,))
            if not work.cancelled():
                work.exception()
            raise


_PARSE_TRANSPORT: ContextVar[tuple[AsyncOpenAIClient, asyncio.AbstractEventLoop, _ActiveParseRequests | None]] = (
    ContextVar("parse_transport")
)
_PARSE_TRACE: ContextVar[tuple[list[dict[str, Any]], Counter[str]]] = ContextVar("parse_trace")
_PARSE_ENCODED_IMAGE: ContextVar[tuple[bytes, tuple[int, int], bytes] | None] = ContextVar(
    "parse_encoded_image", default=None
)
_PARSE_INSTALL_HINT = (
    "Served Parse 3.5 requires the model team's nemotron-parse package. "
    "Install nemo-curator[interleaved_cpu,text_cpu,cv2] for client dependencies, then install nemotron-parse --no-deps."
)


def _rgb_digest(image: Image.Image) -> bytes | None:
    if image.mode != "RGB" or image.info or getattr(image, "encoderinfo", {}):
        return None
    return hashlib.sha256(image.tobytes()).digest()


def _page_metrics(requests: list[dict[str, Any]], images: Counter[str]) -> dict[str, int]:
    """Count every parser request, including those made before a page failed."""
    return {
        "num_requests": len(requests),
        "num_failed_requests": sum("error" in request for request in requests),
        "total_prompt_tokens": sum(request.get("prompt_tokens", 0) for request in requests),
        "total_output_tokens": sum(request.get("completion_tokens", 0) for request in requests),
        "repetition_stops": sum(request.get("finish_reason") == "repetition" for request in requests),
        **images,
    }


def _server_generation_config(sampling_params: dict[str, Any]) -> GenerationConfig:
    config_params = {key: value for key, value in sampling_params.items() if key in _OPENAI_GENERATION_CONFIG_FIELDS}
    extra_body = {key: value for key, value in sampling_params.items() if key not in config_params}
    return GenerationConfig(**config_params, extra_kwargs={"extra_body": extra_body})


RepetitionDetection = tuple[int, int] | tuple[int, int, int]
_REPETITION_FIELDS = ("max_pattern_size", "min_count", "min_pattern_size")


def _validate_repetition_detection(limits: Any, *, supported: bool) -> RepetitionDetection | None:  # noqa: ANN401
    """Validate the maximum pattern size, repeat count, and optional minimum pattern size."""
    if limits is None:
        return None
    if not supported:
        msg = "Repetition detection requires served Parse 3.5 single mode, pages_per_task, and an admitted extraction configuration"
        raise ValueError(msg)
    # vLLM reads a maximum of zero as "off" and rejects a count below two.
    if isinstance(limits, (tuple, list)) and len(limits) in (2, 3) and all(type(value) is int for value in limits):
        max_pattern_size, min_count, *minimum = limits
        if max_pattern_size >= 1 and min_count > 1 and (not minimum or 0 <= minimum[0] <= max_pattern_size):
            return tuple(limits)
    msg = (
        "repetition_detection must be (max_pattern_size >= 1, min_count >= 2) "
        "with an optional third integer 0 <= min_pattern_size <= max_pattern_size"
    )
    raise ValueError(msg)


class _RangeRequests:
    """One event loop, HTTP client, parser pool and request budget for the ranges an actor serves at once.

    Ray runs the calls. Each call's range enters here in arrival order within the pending page and
    byte bounds, and owns its requests until they finish or drain after a failure or cancellation.
    """

    def __init__(self, stage: NemotronParseHTTPClientStage) -> None:
        self._credits = stage.inference_batch_size
        self._submitting = threading.Lock()
        self._closed = False
        # Admitted, unfinished work. Only the event loop reads or writes these.
        self.pending_ranges = self.pending_pages = self.pending_bytes = 0
        started: Future = Future()
        self._thread = threading.Thread(
            target=asyncio.run, args=(self._serve(stage, started),), name="curator-pdf-requests", daemon=True
        )
        self._thread.start()
        self._loop, self._parse_page, self._stop = started.result()

    async def _serve(self, stage: NemotronParseHTTPClientStage, started: Future) -> None:
        try:
            async with stage._page_parser(settle_on_cancel=True) as parse_page:
                self._turn = asyncio.Lock()
                self._released = asyncio.Event()
                stop = asyncio.Event()
                started.set_result((asyncio.get_running_loop(), parse_page, stop))
                await stop.wait()
                # Drain every range before the client and the parser pool close.
                ranges = asyncio.all_tasks() - {asyncio.current_task()}
                for task in ranges:
                    task.cancel()
                await asyncio.gather(*ranges, return_exceptions=True)
        except BaseException as exc:
            if not started.done():
                started.set_exception(exc)
            raise

    def submit(self, rows: list[dict[str, Any]], reuse_encoded_images: bool) -> Future:
        """Start one range. Cancelling the returned future cancels only this range's requests."""
        with self._submitting:
            if self._closed:
                msg = "The range request pool is closed"
                raise RuntimeError(msg)
            return asyncio.run_coroutine_threadsafe(self._parse_range(rows, reuse_encoded_images), self._loop)

    def parse(self, rows: list[dict[str, Any]], reuse_encoded_images: bool) -> tuple[list[dict[str, Any]], int]:
        """Block one Ray call until its range finishes; also return how many ranges it joined."""
        work = self.submit(rows, reuse_encoded_images)
        try:
            return work.result()
        except BaseException:
            # The loop drains an interrupted call's requests. Their credits return as each one stops.
            work.cancel()
            raise

    def close(self) -> None:
        with self._submitting:
            if self._closed:
                return
            self._closed = True
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join()

    async def _parse_range(
        self, rows: list[dict[str, Any]], reuse_encoded_images: bool
    ) -> tuple[list[dict[str, Any]], int]:
        sizes = [len(row.get("binary_content") or b"") for row in rows]
        # asyncio.Lock wakes waiters in arrival order, so one range at a time waits at the front.
        async with self._turn:
            # Enter once no earlier page waits for a request credit. A range larger than the byte
            # allowance may hold it alone.
            while self.pending_pages >= self._credits or (
                self.pending_bytes and self.pending_bytes + sum(sizes) > _PENDING_RANGE_BYTES
            ):
                self._released.clear()
                await self._released.wait()
            joined = self.pending_ranges
            self.pending_ranges += 1
            self.pending_pages += len(rows)
            self.pending_bytes += sum(sizes)

        async def request(row: dict[str, Any], size: int) -> dict[str, Any]:
            try:
                return await self._parse_page(row, reuse_encoded_images)
            finally:
                self.pending_pages -= 1
                self.pending_bytes -= size
                self._released.set()

        try:
            # A failed or cancelled range cancels its own requests and waits for each to stop.
            async with asyncio.TaskGroup() as group:
                requests = [group.create_task(request(row, size)) for row, size in zip(rows, sizes, strict=True)]
        except BaseExceptionGroup as failures:
            # Report the first failure itself, as the one-range path does.
            raise failures.exceptions[0] from None
        finally:
            self.pending_ranges -= 1
        return [request.result() for request in requests], joined


@dataclass
class _HTTPPageResult:
    text: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None


@dataclass
class NemotronParseHTTPClientStage(ProcessingStage[InterleavedBatch, InterleavedBatch]):
    """Run Nemotron Parse 3.5 through an OpenAI-compatible HTTP endpoint.

    The model package supplies prompts and generation settings and decodes the
    response into blocks. Failed pages retain their errors and the endpoint
    must advertise the requested model. Start with 32 concurrent requests per
    worker, then tune on the target hardware and corpus.

    Encoded PNG reuse is optional and limited to verified full-page images in
    single mode. Repetition detection requires a matching extraction contract
    and an endpoint that exposes the request field.
    """

    endpoint: str
    model_name: str
    model_path: str | None = None
    parse_mode: str = field(default="single", kw_only=True)
    triple_regions: str = field(default="union", kw_only=True)
    # Retain the served-stage constructor positions. Parse 3.5 uses model-package settings.
    text_in_pic: bool = False
    task_prompt: str | None = None
    request_timeout_s: float = 300.0
    max_retries: int = 3
    retry_base_delay_s: float = 1.0
    inference_batch_size: int = 4
    max_tokens: int = DEFAULT_MAX_TOKENS
    proc_size: tuple[int, int] = (2048, 1664)
    reuse_encoded_images: bool = field(default=False, kw_only=True)
    repetition_detection: RepetitionDetection | None = field(default=None, kw_only=True)
    concurrent_ranges: int = field(default=1, kw_only=True)

    extraction_config: dict[str, Any] | None = field(default=None, kw_only=True)
    name: str = "nemotron_parse_inference"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    _recovery_tokenizer = None
    _range_requests = None

    def __post_init__(self) -> None:
        if not isinstance(self.endpoint, str) or not self.endpoint.startswith(("http://", "https://")):
            msg = "Parse 3.5 requires an HTTP inference endpoint"
            raise ValueError(msg)
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            msg = "Parse 3.5 requires a served model name"
            raise ValueError(msg)
        if self.max_tokens != DEFAULT_MAX_TOKENS or self.text_in_pic or self.task_prompt is not None:
            msg = "Parse 3.5 takes generation settings and prompts from the model package. Remove max_tokens, text_in_pic, and task_prompt overrides."
            raise ValueError(msg)
        validate_boolean_flags(reuse_encoded_images=self.reuse_encoded_images)
        if self.reuse_encoded_images and self.parse_mode != "single":
            msg = "Encoded image reuse requires served Parse 3.5 single mode"
            raise ValueError(msg)
        self.repetition_detection = _validate_repetition_detection(
            self.repetition_detection, supported=self.parse_mode == "single"
        )
        if self.parse_mode not in ("single", "double", "triple"):
            msg = "parse_mode must be single, double or triple"
            raise ValueError(msg)
        if self.triple_regions not in ("union", "detector"):
            msg = "triple_regions must be union or detector"
            raise ValueError(msg)
        self.max_retries = max(0, int(self.max_retries))
        self.inference_batch_size = int(self.inference_batch_size)
        if self.inference_batch_size < 1:
            msg = "inference_batch_size must be at least 1"
            raise ValueError(msg)
        if type(self.concurrent_ranges) is not int or self.concurrent_ranges < 1:
            msg = "concurrent_ranges must be a positive integer"
            raise ValueError(msg)
        if self.inference_batch_size < _RECOMMENDED_HTTP_CONCURRENCY:
            logger.warning(
                "NemotronParseHTTPClientStage inference_batch_size={} may underutilize the server; "
                "start with 32 concurrent requests per HTTP worker and tune on the target hardware and corpus",
                self.inference_batch_size,
            )

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def ray_stage_spec(self) -> dict[str, Any]:
        return {"is_actor_stage": True}

    def setup(self, worker_metadata: dict | None = None) -> None:  # noqa: ARG002
        # The admitted request is the only record of this setting in the output.
        _validate_repetition_detection(self.repetition_detection, supported=self.extraction_config is not None)
        try:
            from nemotron_parse.inference import DocumentParser
        except ImportError as exc:
            raise ImportError(_PARSE_INSTALL_HINT) from exc
        self._require_served_model()
        self._parser = DocumentParser(model=self.model_name, backend=self._parse_backend)
        if self.extraction_config is not None:
            from nemotron_parse.inference import PROMPT

            self.extraction_config = validate_extraction_config(self.extraction_config)
            if self.parse_mode != "single" or self.extraction_config["parser"] != parser_package_identity():
                msg = "Admitted parser package or parse mode differs from this worker"
                raise ExtractionConfigMismatchError(msg)
            if self.extraction_config["transport"] != {
                "request_timeout_s": self.request_timeout_s,
                "max_retries": self.max_retries,
                "retry_base_delay_s": self.retry_base_delay_s,
            }:
                msg = "Admitted HTTP timeout/retry settings differ from this worker"
                raise ExtractionConfigMismatchError(msg)
            self._parse_generation_config(self._parser.settings["fullpage"], PROMPT, "fullpage")
            if self.repetition_detection is not None:
                self._require_repetition_detection()
            policy = self.extraction_config["projection"].get("page_recovery")
            if policy is not None:
                if policy != "strict-v1" or self.repetition_detection is None or not self.model_path:
                    msg = "Page recovery requires strict-v1, repetition detection and a local model path"
                    raise ValueError(msg)
                from pathlib import Path

                from tokenizers import Tokenizer

                self._recovery_tokenizer = Tokenizer.from_file(str(Path(self.model_path) / "tokenizer.json"))
        if self.concurrent_ranges > 1:
            self._range_requests = _RangeRequests(self)

    def _parse_generation_config(self, settings: Any, prompt: str, stage: str) -> GenerationConfig:  # noqa: ANN401
        sampling = {**asdict(settings), "skip_special_tokens": False}
        if self.repetition_detection is not None:
            limits = dict(zip(_REPETITION_FIELDS, self.repetition_detection, strict=False))
            # vLLM checks the length cap first, and a zero or absent minimum pattern size means one token.
            shortest_stop = (limits.get("min_pattern_size") or 1) * limits["min_count"]
            if max(shortest_stop, limits["max_pattern_size"]) >= settings.max_tokens:
                msg = (
                    "repetition_detection needs max_pattern_size and min_pattern_size * min_count "
                    f"below the parser limit of {settings.max_tokens} tokens"
                )
                raise ValueError(msg)
            sampling["repetition_detection"] = limits
        generation = _server_generation_config(sampling)
        if self.extraction_config is not None:
            request = {"model": self.model_name, "stage": stage, "prompt": prompt, "generation": vars(generation)}
            if request != self.extraction_config["request"]:
                msg = "Effective served request differs from admitted extraction configuration"
                raise ExtractionConfigMismatchError(msg)
        return generation

    def _require_repetition_detection(self) -> None:
        # A vLLM build without the field accepts and ignores it, so only its schema shows the guard is missing.
        url = self.endpoint.rstrip("/").removesuffix("/v1") + "/openapi.json"
        sent = _REPETITION_FIELDS[: len(self.repetition_detection)]
        try:
            with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
                spec = json.load(response)
            body = spec["paths"]["/v1/chat/completions"]["post"]["requestBody"]
            ref = body["content"]["application/json"]["schema"]["$ref"]
            schemas = spec["components"]["schemas"]
            properties = schemas[ref.removeprefix("#/components/schemas/")]["properties"]
            field_schema = properties.get("repetition_detection", {})
            for option in field_schema.get("anyOf", [field_schema]):
                resolved = (
                    schemas[option["$ref"].removeprefix("#/components/schemas/")] if "$ref" in option else option
                )
                if set(sent) <= resolved.get("properties", {}).keys():
                    return
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            msg = f"Cannot verify repetition_detection in the external vLLM chat request schema at {url}: {exc}"
            raise RuntimeError(msg) from exc
        msg = f"The chat request schema at {url} does not declare repetition_detection with {', '.join(sent)}"
        raise RuntimeError(msg)

    def _require_served_model(self) -> None:
        # Page failures become rows rather than raising, so an unusable endpoint must fail here.
        url = f"{self.endpoint.rstrip('/')}/models"
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
                    served = {model["id"] for model in json.loads(response.read())["data"]}
                break
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if attempt == self.max_retries:
                    msg = f"Cannot list models at {url}: {exc}"
                    raise RuntimeError(msg) from exc
                time.sleep(self.retry_base_delay_s * 2**attempt)
        if self.model_name not in served:
            msg = f"{url} does not serve {self.model_name!r}; it serves {sorted(served)}"
            raise RuntimeError(msg)

    def teardown(self) -> None:
        if self._range_requests is not None:
            self._range_requests.close()
            self._range_requests = None
        if getattr(self, "_parser", None) is not None:
            self._parser.close()
            self._parser = None

    def _parse_backend(self, image: Image.Image, *, prompt: str, stage: str, settings: Any) -> dict:  # noqa: ANN401
        client, loop, active = _PARSE_TRANSPORT.get()
        prepared = _PARSE_ENCODED_IMAGE.get()
        reused = (
            self.reuse_encoded_images
            and self.parse_mode == "single"
            and stage == "fullpage"
            and prepared is not None
            and image.size == prepared[1]
            and _rgb_digest(image) == prepared[2]
        )
        image_bytes = prepared[0] if reused else image_to_bytes(image)
        requests, metrics = _PARSE_TRACE.get()
        metrics["image_reuse_count" if reused else "image_encode_count"] += 1
        if self.reuse_encoded_images and not reused:
            metrics["image_reuse_fallback_count"] += 1
        generation = self._parse_generation_config(settings, prompt, stage)

        # The synchronous parser waits on its worker thread; the event loop owns each live HTTP task.
        async def query() -> dict[str, Any]:
            record: dict[str, Any] = {"stage": stage}
            requests.append(record)
            task = asyncio.current_task()
            if active is not None:
                if active.closed:
                    raise asyncio.CancelledError
                if task is not None:
                    active.tasks.add(task)
            try:
                response = await self._query_page(
                    client, image_bytes, "image/png", prompt=prompt, generation_config=generation
                )
            except Exception as exc:
                record["error"] = type(exc).__name__
                raise
            finally:
                if active is not None and task is not None:
                    active.tasks.discard(task)
            output = {"raw_out": response.text, "finish_reason": response.finish_reason}
            usage = {"prompt_tokens": response.prompt_tokens, "completion_tokens": response.output_tokens}
            record.update(output, **usage)
            return {**output, "usage": usage}

        return asyncio.run_coroutine_threadsafe(query(), loop).result()

    async def _parse_pages(
        self, pages: list[dict[str, Any]], *, reuse_encoded_images: bool = False
    ) -> list[dict[str, Any]]:
        async with self._page_parser() as parse_page:
            return await asyncio.gather(*(parse_page(row, reuse_encoded_images) for row in pages))

    @contextlib.asynccontextmanager
    async def _page_parser(
        self, *, settle_on_cancel: bool = False
    ) -> AsyncIterator[Callable[[dict[str, Any], bool], Awaitable[dict[str, Any]]]]:
        """Share the same HTTP client and bounded parser pool across an entire parent."""
        async with self._page_client() as client:
            loop = asyncio.get_running_loop()
            # Not the default executor: the OpenAI client needs that pool while parser threads wait on requests.
            parser_pool = ThreadPoolExecutor(max_workers=self.inference_batch_size)
            semaphore = asyncio.Semaphore(self.inference_batch_size)

            running: dict[asyncio.Future, _ActiveParseRequests] = {}
            closed = False

            async def parse_page(row: dict[str, Any], reuse_encoded_images: bool) -> dict[str, Any]:
                if row.get("materialize_error"):
                    return {**row, "parse_document": None}
                async with semaphore:
                    if closed:
                        raise asyncio.CancelledError
                    context = copy_context()
                    active = _ActiveParseRequests() if settle_on_cancel else None
                    context.run(_PARSE_TRANSPORT.set, (client, loop, active))
                    work = loop.run_in_executor(parser_pool, context.run, self._parse_page, row, reuse_encoded_images)
                    if active is None:
                        return await work
                    running[work] = active
                    try:
                        return await active.wait_for_parser(work)
                    finally:
                        del running[work]

            try:
                yield parse_page
            finally:
                closed = True
                if settle_on_cancel:
                    for active in running.values():
                        active.cancel()
                    await asyncio.to_thread(parser_pool.shutdown, wait=True, cancel_futures=True)
                else:
                    parser_pool.shutdown(wait=False, cancel_futures=True)

    def _parse_page(self, row: dict[str, Any], reuse_encoded_images: bool) -> dict[str, Any]:
        requests: list[dict[str, Any]] = []
        image_metrics: Counter[str] = Counter()
        token = _PARSE_TRACE.set((requests, image_metrics))
        try:
            image_args = (row["binary_content"], True) if reuse_encoded_images else (row["binary_content"],)
            verified_blank = (
                self._recovery_tokenizer is not None and row.get("source_ref") == '{"verified_blank":true}'
            )
            document = (
                {"blocks": [], "page_recovery": {"state": "empty", "reason": "verified_blank"}}
                if verified_blank
                else self._parse_image(*image_args)
            )
            if not verified_blank and (not isinstance(document, dict) or not document.get("blocks")):
                error = {
                    "stage": "parse_output",
                    "type": "NoDecodedBlocks",
                    "message": "Model response produced no decoded blocks",
                    "raw_response": document,
                    "requests": requests,
                }
                result = {**row, "parse_document": None, "materialize_error": json.dumps(error)}
            else:
                result = {**row, "parse_document": json.dumps(document), "materialize_error": None}
        except ExtractionConfigMismatchError:
            raise
        except Exception as exc:  # noqa: BLE001 - Preserve per-page decoder and transport errors.
            error = {
                "stage": getattr(exc, "stage", "parse_request"),
                "type": type(exc).__name__,
                "message": str(exc),
            }
            if (response := getattr(exc, "response", None)) is not None:
                error["raw_response"] = (
                    response
                    if isinstance(response, dict)
                    else {
                        "status_code": getattr(response, "status_code", None),
                        "body": getattr(exc, "body", None),
                    }
                )
            if requests:
                error["requests"] = requests
            result = {**row, "parse_document": None, "materialize_error": json.dumps(error)}
        finally:
            _PARSE_TRACE.reset(token)
        result["_parse_metrics"] = _page_metrics(requests, image_metrics)
        return result

    def _parse_image(self, image_bytes: bytes, reuse_encoded_image: bool = False) -> dict[str, Any]:
        with io.BytesIO(image_bytes) as stream, Image.open(stream) as image:
            prepared = None
            if reuse_encoded_image and self.reuse_encoded_images and self.parse_mode == "single":
                image.load()
                if image.format == "PNG" and image.n_frames == 1 and (digest := _rgb_digest(image)) is not None:
                    prepared = (image_bytes, image.size, digest)
            token = _PARSE_ENCODED_IMAGE.set(prepared)
            try:
                return self._parser.parse(image, mode=self.parse_mode, triple_regions=self.triple_regions)
            except Exception as exc:
                if self._recovery_tokenizer is not None:
                    from nemotron_parse.inference import GenerationError

                    from nemo_curator.stages.interleaved.pdf.nemotron_parse._partial_recovery import recover

                    if isinstance(exc, GenerationError):
                        partial = recover(
                            exc, image.size, self._parser.options, self._recovery_tokenizer, self.repetition_detection
                        )
                        if partial is not None:
                            return partial
                raise
            finally:
                _PARSE_ENCODED_IMAGE.reset(token)

    def _check_parse_task(self, metadata: dict[str, Any]) -> None:
        if getattr(self, "_parser", None) is None:
            msg = "Call setup() before processing served Parse 3.5 pages"
            raise RuntimeError(msg)
        if "pdf_page_chunks" in metadata:
            check_task_extraction_identity(metadata, self.extraction_config, "worker")

    def _prepare_task(self, task: InterleavedBatch) -> tuple[list[dict[str, Any]], bool]:
        self._check_parse_task(task._metadata)
        table = task.to_pyarrow()
        if "page_number" not in table.column_names:
            msg = "Served Parse 3.5 requires physical page numbers; use PDFPreprocessStage(retain_failures=True)"
            raise ValueError(msg)
        pages = table.to_pylist()
        reuse_encoded_images = self.reuse_encoded_images and has_png_batch_provenance(
            task._metadata, (row.get("binary_content") for row in pages)
        )
        return pages, reuse_encoded_images

    def process(self, task: InterleavedBatch) -> InterleavedBatch:
        started = time.perf_counter()
        pages, reuse_encoded_images = self._prepare_task(task)
        if self._range_requests is None:
            rows = asyncio.run(self._parse_pages(pages, reuse_encoded_images=reuse_encoded_images))
        else:
            rows, joined = self._range_requests.parse(pages, reuse_encoded_images)
            self._log_metrics({"ranges_in_flight": joined + 1})
        return self._finish_parse_task(task, rows, started)

    def process_batch(self, tasks: list[InterleavedBatch]) -> list[InterleavedBatch]:
        if len(tasks) <= 1 or self._range_requests is not None:
            return super().process_batch(tasks)

        started = time.perf_counter()
        for task in tasks:
            if not self.validate_input(task):
                msg = f"Task {task!s} failed validation for stage {self}"
                raise ValueError(msg)
        prepared = [self._prepare_task(task) for task in tasks]

        async def parse_ranges() -> list[list[dict[str, Any]]]:
            # All ranges in the actor call share one client and one request budget.
            async with self._page_parser(settle_on_cancel=True) as parse_page, asyncio.TaskGroup() as group:
                pending = [[group.create_task(parse_page(row, reuse)) for row in rows] for rows, reuse in prepared]
            return [[request.result() for request in requests] for requests in pending]

        parsed = asyncio.run(parse_ranges())
        metrics: Counter = Counter()
        outputs = []
        for task, rows in zip(tasks, parsed, strict=True):
            result, counts = self._parse_result(task, rows)
            metrics.update(counts)
            outputs.append(result)
        self._log_metrics(
            {"inference_server_request_time": time.perf_counter() - started, "ranges_per_batch": len(tasks), **metrics}
        )
        return outputs

    def _finish_parse_task(
        self, task: InterleavedBatch, rows: list[dict[str, Any]], started: float, *, includes_rendering: bool = False
    ) -> InterleavedBatch:
        time_metric = "render_parse_time" if includes_rendering else "inference_server_request_time"
        elapsed = time.perf_counter() - started
        result, metrics = self._parse_result(task, rows)
        self._log_metrics({time_metric: elapsed, **metrics})
        return result

    def _parse_result(self, task: InterleavedBatch, rows: list[dict[str, Any]]) -> tuple[InterleavedBatch, Counter]:
        image_counts = Counter(image_reuse_count=0, image_encode_count=0, image_reuse_fallback_count=0)
        metrics = Counter(_page_metrics([], image_counts))
        pages = errors = 0
        for row in rows:
            metrics.update(row.pop("_parse_metrics", {}))
            if row.get("page_number") is not None:
                pages += 1
                errors += bool(row.get("materialize_error"))
        metrics.update(num_input_pages=pages, num_error_pages=errors, num_valid_pages=pages - errors)
        return self._result_batch(task, pa.Table.from_pylist(rows)), metrics

    async def _query_page(
        self,
        client: AsyncOpenAIClient,
        image_bytes: bytes,
        content_type: str,
        *,
        prompt: str,
        generation_config: GenerationConfig,
    ) -> _HTTPPageResult:
        image_url = f"data:{content_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"
        response = await client.query_model_response(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            generation_config=generation_config,
        )

        choice = response.choices[0] if response.choices else None
        usage = response.usage
        return _HTTPPageResult(
            text=str(getattr(getattr(choice, "message", None), "content", "") or ""),
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            finish_reason=getattr(choice, "finish_reason", None),
        )

    @contextlib.asynccontextmanager
    async def _page_client(self) -> AsyncIterator[AsyncOpenAIClient]:
        client = AsyncOpenAIClient(
            max_concurrent_requests=self.inference_batch_size,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay_s,
            api_key="unused",  # pragma: allowlist secret
            base_url=self.endpoint.rstrip("/"),
            timeout=self.request_timeout_s,
        )

        try:
            yield client
        finally:
            if hasattr(client, "client"):
                with contextlib.suppress(Exception):
                    await client.client.close()

    def _result_batch(self, task: InterleavedBatch, table: pa.Table) -> InterleavedBatch:
        metadata = dict(task._metadata)
        metadata["proc_size"] = list(self.proc_size)
        metadata["model_path"] = self.model_path or self.model_name
        metadata.pop(PNG_METADATA_KEY, None)
        metadata["parse_mode"] = self.parse_mode
        metadata["inference_server_endpoint"] = self.endpoint

        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=table,
            _metadata=metadata,
            _stage_perf=task._stage_perf,
        )


# Keep the original public import name for callers migrating to a served stage.
NemotronParseInferenceStage = NemotronParseHTTPClientStage
