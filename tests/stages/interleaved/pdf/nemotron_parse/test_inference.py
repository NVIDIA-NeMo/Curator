# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of tracked page outcomes in the HTTP inference stage."""

from __future__ import annotations

import asyncio
import base64
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pyarrow as pa
import pytest
from openai import APIStatusError

from nemo_curator.models.client.openai_client import AsyncOpenAIClient
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage, _RequestBudget
from nemo_curator.tasks import InterleavedBatch

_ENDPOINT = "http://localhost/v1"
_BLANK = '{"verified_blank":true}'
_TEXT = "This paragraph has a complete body and a closing class tag."
_BLOCK = f"<x_0.00><y_0.00>{_TEXT}<x_1.00><y_0.50><class_Text>"


def _batch(*pages: dict[str, object], tracked: bool = True) -> InterleavedBatch:
    rows = [
        {
            "sample_id": "doc",
            "position": index,
            "modality": "page_image",
            "binary_content": b"image",
            "source_ref": None,
            "materialize_error": None,
            **page,
        }
        for index, page in enumerate(pages)
    ]
    metadata = {"track_pages": True} if tracked else {}
    return InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist(rows), _metadata=metadata)


def _response(text: str, reason: str = "stop") -> SimpleNamespace:
    choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=reason)
    return SimpleNamespace(choices=[choice], usage=None)


def test_actor_tasks_share_preparation_budget_and_finish_independently() -> None:
    stage = NemotronParseHTTPClientStage(endpoint=_ENDPOINT, inference_batch_size=2, concurrent_tasks=2)
    stage.setup()
    started = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    active: set[bytes] = set()
    peak = 0

    class Image(bytes):
        def __bytes__(self) -> bytes:
            nonlocal peak
            with lock:
                active.add(self)
                peak = max(peak, len(active))
            return super().__bytes__()

    def run(*names: bytes) -> list[str]:
        task = _batch(*({} for _ in names))
        frame = task.to_pandas()
        frame["binary_content"] = [Image(name) for name in names]
        task.data = frame
        result = copy(stage).process(task)
        assert result is not None
        return result.to_pyarrow()["text_content"].to_pylist()

    async def create(*, messages: list[dict[str, Any]], **_kwargs: object) -> SimpleNamespace:
        name = base64.b64decode(messages[0]["content"][1]["image_url"]["url"].split(",", 1)[1])
        if name == b"slow":
            started.set()
            assert await asyncio.to_thread(release.wait, 5)
        else:
            await asyncio.sleep(0)
        with lock:
            active.remove(name)
        return _response(name.decode())

    with patch("nemo_curator.models.client.openai_client.AsyncOpenAI") as sdk, ThreadPoolExecutor(2) as pool:
        sdk.return_value.chat.completions.create = create
        sdk.return_value.close = AsyncMock()
        slow = pool.submit(run, b"slow")
        try:
            assert started.wait(5)
            fast = pool.submit(run, b"one", b"two", b"three")
            assert fast.result(timeout=5) == ["one", "two", "three"]
            assert not slow.done()
        finally:
            release.set()
        assert slow.result(timeout=5) == ["slow"]
        assert sdk.return_value.close.await_count == 2
    assert peak == 2
    assert not active


@pytest.mark.parametrize("handoff", [False, True])
def test_cancelled_waiter_does_not_leak_or_duplicate_credit(handoff: bool) -> None:
    budget = _RequestBudget(1)

    async def acquire() -> None:
        async with budget.slot():
            return

    async def race() -> None:
        async with budget.slot():
            waiter = asyncio.create_task(acquire())
            await asyncio.sleep(0)
            if not handoff:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
        if handoff:
            waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        async with budget.slot():
            next_waiter = asyncio.create_task(acquire())
            await asyncio.sleep(0)
            assert not next_waiter.done()
        await next_waiter

    asyncio.run(asyncio.wait_for(race(), timeout=2))


def test_concurrent_tasks_require_worker_setup() -> None:
    stage = NemotronParseHTTPClientStage(endpoint=_ENDPOINT, concurrent_tasks=2)
    with pytest.raises(RuntimeError, match="setup"):
        stage.process(_batch({}))


def test_page_window_bounds_preparation_and_refills_before_slow_page_finishes() -> None:
    stage = NemotronParseHTTPClientStage(endpoint=_ENDPOINT, inference_batch_size=2)
    completed: list[str] = []
    prepared: list[str] = []
    active = peak = 0
    refilled = asyncio.Event()

    class Image(bytes):
        def __bytes__(self) -> bytes:
            prepared.append(self.decode())
            assert len(prepared) - len(completed) <= stage.inference_batch_size
            return super().__bytes__()

    task = _batch({}, {"materialize_error": "failed"}, {}, {"source_ref": _BLANK}, {}, {})
    frame = task.to_pandas()
    frame["binary_content"] = [Image(b"slow"), None, Image(b"fast"), None, Image(b"third"), Image(b"last")]
    task.data = frame

    async def create(*, messages: list[dict[str, Any]], **_kwargs: object) -> SimpleNamespace:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        url = messages[0]["content"][1]["image_url"]["url"]
        page = base64.b64decode(url.split(",", 1)[1]).decode()
        if page == "slow":
            await asyncio.wait_for(refilled.wait(), timeout=2)
        elif page == "fast":
            await asyncio.sleep(0)
            assert encode.call_count == 2
        elif page == "third":
            refilled.set()
        active -= 1
        completed.append(page)
        response = _response(page, "length" if page == "last" else "stop")
        response.usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2)
        return response

    with (
        patch("nemo_curator.models.client.openai_client.AsyncOpenAI") as sdk,
        patch.object(base64, "b64encode", wraps=base64.b64encode) as encode,
        patch.object(stage, "_log_metrics") as log_metrics,
    ):
        sdk.return_value.chat.completions.create = create
        sdk.return_value.close = AsyncMock()
        result = stage.process(task)
    sdk.return_value.close.assert_awaited_once()
    assert peak == stage.inference_batch_size
    assert prepared == ["slow", "fast", "third", "last"]
    assert completed[:2] == ["fast", "third"]
    assert result is not None
    table = result.to_pyarrow()
    assert table["text_content"].to_pylist() == ["slow", "", "fast", "", "third", ""]
    assert table["materialize_error"].to_pylist() == [None, "failed", None, None, None, "length"]
    assert table["source_ref"][3].as_py() == _BLANK
    metrics = log_metrics.call_args.args[0]
    assert (metrics["num_input_pages"], metrics["num_valid_pages"], metrics["num_skipped_pages"]) == (6, 4, 2)
    assert (metrics["total_prompt_tokens"], metrics["total_output_tokens"]) == (12, 8)
    assert metrics["total_output_chars"] == len("slowfastthirdlast")
    assert metrics["num_incomplete_outputs"] == 1
    assert metrics["num_empty_outputs"] == 0


@pytest.mark.parametrize("concurrent_tasks", [1, 2])
def test_fatal_request_cancels_and_drains_siblings_before_client_close(concurrent_tasks: int) -> None:
    events: list[str] = []
    error = APIStatusError("unauthorized", response=Mock(status_code=401), body=None)

    async def create(**_kwargs: object) -> SimpleNamespace:
        events.append("start")
        if len(events) == 1:
            try:
                await asyncio.wait_for(asyncio.Event().wait(), timeout=2)
            except asyncio.CancelledError:
                await asyncio.sleep(0)
                events.append("cancelled")
                raise
        raise error

    async def close() -> None:
        events.append("closed")

    stage = NemotronParseHTTPClientStage(endpoint=_ENDPOINT, inference_batch_size=2, concurrent_tasks=concurrent_tasks)
    stage.setup()
    with patch("nemo_curator.models.client.openai_client.AsyncOpenAI") as sdk:
        sdk.return_value.chat.completions.create = create
        sdk.return_value.close = close
        with pytest.raises(APIStatusError) as caught:
            stage.process(_batch({}, {}, {}, {}))
    assert caught.value is error
    assert events == ["start", "start", "cancelled", "closed"]


@pytest.mark.parametrize(("error", "source"), [("render_failed", None), (None, _BLANK)])
def test_missing_images_preserve_entire_batch_without_http(error: str | None, source: str | None) -> None:
    page: dict[str, object] = {"binary_content": None, "materialize_error": error, "source_ref": source}
    with patch.object(AsyncOpenAIClient, "query_model_response") as query:
        result = NemotronParseHTTPClientStage(endpoint=_ENDPOINT).process(_batch(page, page))
    query.assert_not_called()
    assert result is not None
    table = result.to_pyarrow()
    assert table["position"].to_pylist() == [0, 1]
    assert table["source_ref"].to_pylist() == [source, source]
    assert table["materialize_error"].to_pylist() == [error, error]
    assert table["partial_reason"].to_pylist() == [None, None]
    assert table["text_content"].to_pylist() == ["", ""]


def test_page_failures_are_isolated_and_default_to_no_recovery() -> None:
    task = _batch(
        {"binary_content": None},
        {"source_ref": '{"page":1}'},
        {"materialize_error": "render_failed"},
        {},
        {"source_ref": _BLANK},
        {},
        {},
        {},
        {},
    )
    responses = [
        TimeoutError("sensitive transport details"),
        _response(_BLOCK, "length"),
        _response(_BLOCK, "repetition"),
        _response("   "),
        _response("sensitive server details", "error"),
        _response(_BLOCK),
    ]
    with patch.object(AsyncOpenAIClient, "query_model_response", side_effect=responses) as query:
        result = NemotronParseHTTPClientStage(endpoint=_ENDPOINT, inference_batch_size=1).process(task)
    assert result is not None
    assert query.await_count == len(responses)
    table = result.to_pyarrow()
    assert table["source_ref"].to_pylist() == task.to_pyarrow()["source_ref"].to_pylist()
    assert table["materialize_error"].to_pylist() == [
        "missing_image",
        "request_error",
        "render_failed",
        "length",
        None,
        "repetition",
        "empty_response",
        "incomplete_generation",
        None,
    ]
    assert table["text_content"].to_pylist() == [""] * 8 + [_BLOCK]
    assert table["partial_reason"].null_count == len(table)


def test_all_failed_requests_keep_rows_without_error_payloads() -> None:
    responses = [
        APIStatusError("private server details", response=Mock(status_code=503), body=None),
        SimpleNamespace(error="private server details"),
        SimpleNamespace(choices=[], usage=None),
    ]
    with patch.object(AsyncOpenAIClient, "query_model_response", side_effect=responses):
        result = NemotronParseHTTPClientStage(endpoint=_ENDPOINT, inference_batch_size=1).process(_batch({}, {}, {}))
    assert result is not None
    table = result.to_pyarrow()
    assert table["text_content"].to_pylist() == ["", "", ""]
    assert table["materialize_error"].to_pylist() == ["request_error", "request_error", "empty_response"]


def test_recovered_prefixes_decode_as_body_blocks() -> None:
    pytest.importorskip("nemotron_parse.engine.text_cleanup")
    from nemotron_parse.postprocessing import postprocess_document

    responses = [
        _response(_BLOCK + "<x_0.00><y_0.50>unfinished", "length"),
        _response(_BLOCK + "loop " * 12, "repetition"),
        _response(_BLOCK),
    ]
    stage = NemotronParseHTTPClientStage(endpoint=_ENDPOINT, inference_batch_size=1, recover_partial_pages=True)
    with patch.object(AsyncOpenAIClient, "query_model_response", side_effect=responses):
        result = stage.process(_batch({}, {}, {}))
    assert result is not None
    table = result.to_pyarrow()
    assert table["partial_reason"].to_pylist() == ["length", "repetition", None]
    assert table["materialize_error"].to_pylist() == [None, None, None]
    for raw in table["text_content"].to_pylist():
        assert raw == _BLOCK
        assert [block["content"] for block in postprocess_document(raw)["blocks"]] == [_TEXT]


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (_BLOCK, "repetition"),
        (_BLOCK + "...", "repetition"),
        (_BLOCK + "loop " * 12, "error"),
        (_BLOCK.replace("class_Text", "class_Page-header"), "length"),
        (_BLOCK.replace(_TEXT, "repeated phrase " * 30), "length"),
        (_BLOCK * 5, "length"),
        (_BLOCK.replace("0.00", "0..0"), "length"),
        (_BLOCK.replace("1.00", "1.20"), "length"),
        (_BLOCK.removesuffix("<class_Text>"), "length"),
    ],
)
def test_recovery_rejects_unsafe_or_unverified_output(raw: str, reason: str) -> None:
    pytest.importorskip("nemotron_parse.engine.text_cleanup")
    stage = NemotronParseHTTPClientStage(endpoint=_ENDPOINT, recover_partial_pages=True)
    with patch.object(AsyncOpenAIClient, "query_model_response", return_value=_response(raw, reason)):
        result = stage.process(_batch({}))
    assert result is not None
    (row,) = result.to_pyarrow().to_pylist()
    assert row["materialize_error"]
    assert row["text_content"] == ""
    assert row["partial_reason"] is None


def test_configuration_and_system_errors_propagate() -> None:
    stage = NemotronParseHTTPClientStage(endpoint=_ENDPOINT)
    response = Mock(status_code=401)
    for exc in (APIStatusError("unauthorized", response=response, body=None), MemoryError(), ValueError()):
        with patch.object(AsyncOpenAIClient, "query_model_response", side_effect=exc), pytest.raises(type(exc)):
            stage.process(_batch({}))


def test_untracked_requests_still_fail_the_task() -> None:
    stage = NemotronParseHTTPClientStage(endpoint=_ENDPOINT)
    assert stage.process(_batch({"binary_content": None}, tracked=False)) is None
    with (
        patch.object(AsyncOpenAIClient, "query_model_response", side_effect=TimeoutError),
        pytest.raises(TimeoutError),
    ):
        stage.process(_batch({}, tracked=False))
