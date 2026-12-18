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

"""Served parser integration with the actual optional model package."""

import asyncio
import base64
import copy
import io
import json
import sys
import threading
import time
import urllib.error
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.stages.interleaved.pdf.nemotron_parse import inference
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import (
    PNG_METADATA_KEY,
    image_to_bytes,
    png_batch_provenance,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    ExtractionConfigMismatchError,
    output_version,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import InterleavedBatch
from tests.stages.interleaved.pdf.nemotron_parse import parser_stand_in
from tests.stages.interleaved.pdf.nemotron_parse.utils import (
    TABLE,
    chat_request_spec,
    fullpage_request,
    manifest_task,
    serve_colours,
    stage_lifecycle,
    warn_writer,
    write_colour_pdf,
)
from tests.utils.nemotron_parse_pdf_helpers import TEST_EXTRACTION_CONFIG

PARSED_TABLE = {"raw_out": TABLE, "blocks": [{"class": "Table", "bbox": [0.1, 0.1, 0.9, 0.9], "content": "<table/>"}]}
MODE_STAGES = [
    ("single", ("fullpage",)),
    ("double", ("fullpage", "crop")),
    ("triple", ("fullpage", "detection", "crop")),
]


served_client = partial(
    inference.NemotronParseHTTPClientStage, endpoint="http://unused/v1", model_name="served", parse_mode="single"
)


@pytest.mark.parametrize(
    "tail", [(), (3, 1.0, 4, 8192, (2048, 1664), "custom", Resources(cpus=2))], ids=["short", "full"]
)
def test_added_options_do_not_rebind_positional_client_arguments(tail: tuple):
    stage = inference.NemotronParseHTTPClientStage("http://unused/v1", "served", None, False, None, 120.0, *tail)
    assert not stage.text_in_pic
    assert stage.task_prompt is None
    assert stage.request_timeout_s == 120.0
    assert stage.parse_mode == "single"
    assert stage.extraction_config is None
    if tail:
        assert stage.name == "custom"
        assert stage.resources.cpus == 2


def test_original_inference_stage_name_constructs_a_served_parse35_stage():
    client = inference.NemotronParseInferenceStage(endpoint="http://unused/v1", model_name="served")
    assert isinstance(client, inference.NemotronParseHTTPClientStage)
    assert client.parse_mode == "single"


def test_original_inference_stage_rejects_an_offline_model_path():
    with pytest.raises(ValueError, match="requires an HTTP inference endpoint"):
        inference.NemotronParseInferenceStage("/models/parse", True)


def test_requires_a_positive_inference_batch_size():
    with pytest.raises(ValueError, match="inference_batch_size must be at least 1"):
        served_client(inference_batch_size=0)


def test_disallows_legacy_parse_mode():
    with pytest.raises(ValueError, match="parse_mode must be single, double or triple"):
        served_client(parse_mode=None)


@pytest.fixture(autouse=True)
def discovery(monkeypatch: pytest.MonkeyPatch) -> Mock:
    get = Mock(side_effect=lambda *_a, **_k: io.BytesIO(b'{"data": [{"id": "served"}]}'))
    monkeypatch.setattr(inference.urllib.request, "urlopen", get)
    return get


@dataclass(frozen=True)
class Settings:
    temperature: float = 0.0
    top_k: int = 1
    max_tokens: int = 8744


def stubbed_client(parse: Callable, **options) -> inference.NemotronParseHTTPClientStage:
    """Use Curator's real client and a callable in place of the optional parser."""
    client = served_client(**options)
    client._parser = Mock(parse=parse)
    return client


def transport_client(
    endpoint: str = "http://unused/v1", *, stages: tuple[str, ...] = ("fullpage",), **options
) -> inference.NemotronParseHTTPClientStage:
    def parse(image: Image.Image, **_kwargs) -> dict:
        document = dict(PARSED_TABLE)
        for name in stages:
            document.update(client._parse_backend(image, prompt="p", stage=name, settings=Settings()))
        return document

    client = stubbed_client(parse, endpoint=endpoint, **options)
    return client


@contextmanager
def http_client(
    endpoint: SimpleNamespace, limit: int = 2, *, timeout: int = 2, **options
) -> Iterator[inference.NemotronParseHTTPClientStage]:
    """Run the real HTTP transport with the test parser and close all worker resources."""
    client = transport_client(endpoint.endpoint, inference_batch_size=limit, request_timeout_s=timeout, **options)
    if client.concurrent_ranges > 1:
        client._range_requests = inference._RangeRequests(client)
    with stage_lifecycle(client):
        yield client


# Socket timeouts must never release a held request before the test checks cancellation.
range_client = partial(http_client, timeout=60, concurrent_ranges=2, reuse_encoded_images=True)


def table_completion() -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=TABLE), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3),
    )


def mock_transport(monkeypatch: pytest.MonkeyPatch, query: Callable) -> Mock:
    sdk = SimpleNamespace(query_model_response=query, client=SimpleNamespace(close=AsyncMock()))
    constructor = Mock(return_value=sdk)
    monkeypatch.setattr(inference, "AsyncOpenAIClient", constructor)
    return constructor


def count_image_saves():
    """Record calls while still running Pillow's real encoder."""
    return patch.object(Image.Image, "save", autospec=True, side_effect=Image.Image.save)


def task(colors: tuple[str, ...] = ("red",), *, marked: bool = False):
    producer = PDFPreprocessStage(retain_failures=True)
    rows = [
        producer._page_row("pdf", "pdf.pdf", "source", index, Image.new("RGB", (220, 170), color))
        for index, color in enumerate(colors)
    ]
    metadata = {PNG_METADATA_KEY: png_batch_provenance(row["binary_content"] for row in rows)} if marked else {}
    # Keep exercising envelopes produced before verified-blank source references were added.
    table = pa.Table.from_pylist(rows).drop(["source_ref"])
    return InterleavedBatch(dataset_name="test", data=table, _metadata=metadata)


@pytest.mark.parametrize("retain_failures", [False, True])
def test_served_composition_requires_physical_page_identity(rendered_pdfs: Callable, retain_failures: bool):
    images = [Image.new("RGB", (37, 29), color) for color in ("red", "blue")]
    producer = rendered_pdfs({"pages.pdf": images}, retain_failures=retain_failures)
    batch = producer.process(manifest_task({"file_name": "pages.pdf", "url": "source"}))
    parse = Mock(return_value=PARSED_TABLE)
    client = stubbed_client(parse)
    if not retain_failures:
        with pytest.raises(ValueError, match="retain_failures=True"):
            client.process(batch)
        parse.assert_not_called()
        return
    result = projected_rows(client, batch)
    assert parse.call_count == 2
    assert client._custom_metrics["num_valid_pages"] == 2
    assert [row["page_number"] for row in result if row["modality"] == "table"] == [0, 1]


@pytest.mark.parametrize(("mode", "expected"), MODE_STAGES)
def test_real_parser_modes(mode: str, expected: tuple[str, ...]):
    package = pytest.importorskip("nemotron_parse.inference")
    calls = []

    def backend(image: Image.Image, *, prompt: str, stage: str, settings: object) -> dict:
        calls.append((stage, prompt, asdict(settings), image.size))
        return {"raw_out": TABLE, "finish_reason": "stop", "usage": {"completion_tokens": 7}}

    stage = real_parser(backend, mode)
    with stage_lifecycle(stage):
        result = stage.process(task())
        document = json.loads(result.to_pyarrow().to_pylist()[0]["parse_document"])
        assert tuple(entry[0] for entry in calls) == expected
        assert calls[0][1] == package.PROMPT
        assert calls[0][2] == asdict(package.GenerationSettings())
        if mode == "triple":
            assert calls[1][1] == package.DETECT_PROMPT
            assert calls[1][2] == asdict(package.GenerationSettings(max_tokens=4096))
        if mode != "single":
            assert calls[-1][2] == asdict(package.GenerationSettings(temperature=0.1, repetition_penalty=1.0))
        assert document["coordinate_frame"] == "content_normalized"
        projected = NemotronParsePostprocessStage().process(result).to_pyarrow().to_pylist()
        tables = [row for row in projected if row["modality"] == "table"]
        assert tables
        assert all(row["content_type"] == "text/html" for row in tables)
        assert "<table" in tables[0]["text_content"]
    assert stage._parser is None


def real_parser(backend: Callable, mode: str = "single") -> inference.NemotronParseHTTPClientStage:
    pytest.importorskip("nemotron_parse.inference")
    stage = served_client(parse_mode=mode)
    stage._parse_backend = backend
    stage.setup()
    return stage


def projected_rows(client: inference.NemotronParseHTTPClientStage, batch: InterleavedBatch) -> list[dict]:
    with stage_lifecycle(client):
        return NemotronParsePostprocessStage().process(client.process(batch)).to_pyarrow().to_pylist()


def failed_sibling(stage: inference.NemotronParseHTTPClientStage) -> dict:
    """Parse the red and blue pages, checking the surviving table beside the failed page."""
    rows = projected_rows(stage, task(("red", "blue")))
    [failed] = [row for row in rows if row["materialize_error"]]
    assert failed["page_number"] == 0
    assert any(row["page_number"] == 1 and row["modality"] == "table" for row in rows)
    return json.loads(failed["materialize_error"])


@pytest.mark.parametrize(
    ("raw", "reason", "error_type"),
    [("unfinished", "length", "GenerationError"), ("<x_0.1><y_0.2>Unclosed map labels", "stop", "NoDecodedBlocks")],
)
def test_real_parser_retains_failed_page_and_successful_sibling(raw: str, reason: str, error_type: str):
    def backend(image: Image.Image, **_kwargs) -> dict:
        if image.getpixel((0, 0))[0] > 0:
            return {"raw_out": raw, "finish_reason": reason}
        return {"raw_out": TABLE, "finish_reason": "stop"}

    error = failed_sibling(real_parser(backend))
    assert error["type"] == error_type
    if error_type == "NoDecodedBlocks":
        assert error["raw_response"]["stages"]["fullpage"]["raw_out"] == raw


def test_real_parser_uses_bounded_existing_transport(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("nemotron_parse.inference")
    active = peak = 0
    requests = []
    both_active = asyncio.Event()

    async def query(**kwargs) -> SimpleNamespace:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        requests.append(kwargs)
        if active == 2:
            both_active.set()
        await asyncio.wait_for(both_active.wait(), timeout=10)
        active -= 1
        return table_completion()

    transport = mock_transport(monkeypatch, query)
    stage = served_client(inference_batch_size=2, max_retries=7, request_timeout_s=91)
    with stage_lifecycle(stage, setup=True):
        result = stage.process(task(("red", "blue", "green", "yellow")))
        table = result.to_pyarrow()
        assert table.num_rows == len(requests) == 4
        assert table["materialize_error"].null_count == 4
        # Assertions inside query would be caught and retained as page errors.
        for request in requests:
            assert request["messages"][0]["content"][0]["text"].endswith("<predict_text_in_pic>")
            assert request["generation_config"].temperature == 0.2
        assert peak == 2
        transport.assert_called_once()
        assert transport.call_args.kwargs["max_retries"] == 7
        assert transport.call_args.kwargs["timeout"] == 91
        transport.return_value.client.close.assert_awaited_once()


def test_full_parser_pool_does_not_starve_client_threads(monkeypatch: pytest.MonkeyPatch):
    async def query(**_kwargs) -> SimpleNamespace:
        # The OpenAI SDK runs part of each request on the loop's default executor.
        await asyncio.to_thread(lambda: None)
        return table_completion()

    mock_transport(monkeypatch, query)
    stage = transport_client(inference_batch_size=32)
    with stage_lifecycle(stage):
        pages = task(("red",) * 32).to_pyarrow().to_pylist()
        rows = asyncio.run(asyncio.wait_for(stage._parse_pages(pages), timeout=30))
    assert len(rows) == 32
    assert not any(row["materialize_error"] for row in rows)


def test_prior_render_failure_is_not_sent_to_model():
    rows = task().to_pyarrow().to_pylist()
    rows[0]["binary_content"] = None
    rows[0]["materialize_error"] = json.dumps({"stage": "render_pdf", "message": "bad page"})
    stage = stubbed_client(lambda *_a, **_k: pytest.fail("must not infer a render failure"))
    metadata, failed = projected_rows(stage, InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist(rows)))
    assert (metadata["position"], metadata["modality"], metadata["materialize_error"]) == (-1, "metadata", None)
    assert (failed["position"], failed["modality"], failed["page_number"]) == (0, "text", 0)
    assert failed["materialize_error"] == rows[0]["materialize_error"]


@pytest.mark.parametrize("failure_stage", ["fullpage", "detection", "crop"])
def test_each_generation_stage_failure_has_one_error_row(failure_stage: str):
    calls = []

    def backend(_image: Image.Image, *, stage: str, **_kwargs) -> dict:
        calls.append(stage)
        return {"raw_out": TABLE, "finish_reason": "length" if stage == failure_stage else "stop"}

    _, failed = projected_rows(real_parser(backend, "triple"), task())
    assert json.loads(failed["materialize_error"])["stage"] == failure_stage
    assert calls.count(failure_stage) == 1


def test_http_status_error_retains_failed_page_and_sibling():
    import httpx
    from openai import APIStatusError

    response = httpx.Response(400, request=httpx.Request("POST", "http://unused/v1/chat/completions"))

    def parse(image: Image.Image, **_kwargs) -> dict:
        if image.getpixel((0, 0))[0] > 0:
            message = "bad request"
            raise APIStatusError(message, response=response, body={"error": message})
        return PARSED_TABLE

    assert failed_sibling(stubbed_client(parse))["type"] == "APIStatusError"


def test_endpoint_must_list_served_model(discovery: Mock):
    stage = served_client(endpoint="http://unused/v1/", max_retries=1, retry_base_delay_s=0)
    stage._require_served_model()
    discovery.side_effect = [io.BytesIO(b'{"data": [{"id": "other"}]}')]
    with pytest.raises(RuntimeError, match=r"does not serve 'served'; it serves \['other'\]"):
        stage._require_served_model()
    discovery.reset_mock()
    discovery.side_effect = urllib.error.URLError("refused")
    with pytest.raises(RuntimeError, match="Cannot list models at http://unused/v1/models"):
        stage._require_served_model()
    assert [call.args[0] for call in discovery.call_args_list] == ["http://unused/v1/models"] * 2


def test_malformed_output_keeps_raw_response_and_physical_error_row():
    raw = "<x_0.1>unfinished map labels"
    stage = stubbed_client(Mock(return_value={"raw_out": raw, "blocks": []}))
    (failed,) = (row for row in projected_rows(stage, task()) if row["materialize_error"])
    assert failed["page_number"] == 0
    error = json.loads(failed["materialize_error"])
    assert error["type"] == "NoDecodedBlocks"
    assert error["raw_response"]["raw_out"] == raw
    assert stage._custom_metrics["num_valid_pages"] == 0
    assert stage._custom_metrics["num_error_pages"] == 1


def request_metrics(client: inference.NemotronParseHTTPClientStage) -> tuple[InterleavedBatch, dict]:
    with stage_lifecycle(client):
        return client.process(task()), client._custom_metrics


@pytest.mark.parametrize(("mode", "stages"), MODE_STAGES)
def test_served_metrics_count_every_stage_response(http_endpoint: SimpleNamespace, mode: str, stages: tuple[str, ...]):
    result, metrics = request_metrics(transport_client(http_endpoint.endpoint, parse_mode=mode, stages=stages))
    assert len(http_endpoint.requests) == len(stages)
    assert result._metadata["inference_server_endpoint"] == http_endpoint.endpoint
    assert result._metadata["model_path"] == "served"
    assert result._metadata["proc_size"] == [2048, 1664]
    assert "inference_server_request_time" in metrics
    assert "vllm_inference_time" not in metrics
    assert "_parse_metrics" not in result.to_pyarrow().column_names
    assert metrics["num_valid_pages"] == 1
    assert metrics["num_requests"] == len(stages)
    assert metrics["total_prompt_tokens"] == 2 * len(stages)
    assert metrics["total_output_tokens"] == 3 * len(stages)


def test_failed_page_keeps_prior_request_usage_and_raw_response(monkeypatch: pytest.MonkeyPatch):
    response = AsyncMock(side_effect=[table_completion(), RuntimeError("crop connection failed")])
    mock_transport(monkeypatch, response)
    result, metrics = request_metrics(transport_client(parse_mode="double", stages=("fullpage", "crop")))
    error = json.loads(result.to_pyarrow().to_pylist()[0]["materialize_error"])
    assert error["requests"][0]["raw_out"] == TABLE
    assert metrics["num_requests"] == 2
    assert metrics["num_failed_requests"] == 1
    assert metrics["total_output_tokens"] == 3
    assert metrics["num_valid_pages"] == 0


def compare_reuse_modes(endpoint: SimpleNamespace, ingest: Callable[[bool], pa.Table]) -> pa.Table:
    """Keep SDK requests (including duplicates) and complete Parquet output identical with reuse enabled."""
    start = len(endpoint.raw)
    original = ingest(False)
    split = len(endpoint.raw)
    reused = ingest(True)
    assert sorted(endpoint.raw[start:split]) == sorted(endpoint.raw[split:])
    assert original.equals(reused)
    return reused


def test_reused_producer_pngs_preserve_actual_sdk_parser_and_parquet(
    http_endpoint: SimpleNamespace, rendered_pdfs: Callable, tmp_path: Path
):
    pytest.importorskip("nemotron_parse.inference")
    images = {
        "alpha.pdf": [Image.new("RGB", (37, 29), color) for color in ("red", "blue")],
        "beta.pdf": [Image.frombytes("RGB", (31, 23), bytes((i * 17) % 256 for i in range(31 * 23 * 3)))],
    }
    encode_counts = []

    def ingest(enabled: bool) -> pa.Table:
        producer = rendered_pdfs(images, retain_failures=True, reuse_encoded_images=enabled)
        batch = producer.process(
            manifest_task(*({"file_name": name} for name in images), metadata={"source_files": list(images)})
        )
        rows = batch.to_pyarrow().to_pylist()
        for row, response in zip(
            rows, (("unfinished", "length"), (TABLE, "stop"), ("malformed", "stop")), strict=True
        ):
            image_url = "data:image/png;base64," + base64.b64encode(row["binary_content"]).decode("ascii")
            http_endpoint.outputs[image_url] = response
        client = served_client(endpoint=http_endpoint.endpoint, inference_batch_size=3, reuse_encoded_images=enabled)
        with stage_lifecycle(client, setup=True):
            with count_image_saves() as encoded:
                inferred = client.process(batch)
            encode_counts.append(encoded.call_count)
            projected = NemotronParsePostprocessStage().process(inferred)
            writer = warn_writer(tmp_path / str(enabled), schema=projected.to_pyarrow().schema)
            written = writer.process(projected)
        assert inference._PARSE_ENCODED_IMAGE.get() is None
        return pq.read_table(written.data[0])

    rows = compare_reuse_modes(http_endpoint, ingest).to_pylist()
    assert encode_counts == [3, 0]
    failed = [(row["pdf_name"], row["page_number"]) for row in rows if row["materialize_error"]]
    assert sorted(failed) == [("alpha.pdf", 0), ("beta.pdf", 0)]
    assert any(row["pdf_name"] == "alpha.pdf" and row["page_number"] == 1 for row in rows)


@pytest.mark.parametrize(
    "case", ["eligible", "missing", "unknown", "stale", "rgba", "metadata", "mutated", "in_place", "crop"]
)
def test_encoded_image_reuse_falls_back_without_changing_request_pixels(http_endpoint: SimpleNamespace, case: str):
    rows = task().to_pyarrow().to_pylist()
    if case == "rgba":
        image = Image.new("RGBA", (220, 170), (255, 0, 0, 127))
        rows[0]["binary_content"] = image_to_bytes(image)
    elif case == "metadata":
        from PIL.PngImagePlugin import PngInfo

        info = PngInfo()
        info.add_text("source", "external")
        stream = io.BytesIO()
        Image.new("RGB", (220, 170), "red").save(stream, format="PNG", pnginfo=info)
        rows[0]["binary_content"] = stream.getvalue()
    metadata = {PNG_METADATA_KEY: png_batch_provenance(row["binary_content"] for row in rows)}
    if case == "missing":
        metadata.clear()
    elif case == "unknown":
        metadata[PNG_METADATA_KEY]["pillow"] = "unknown"
    elif case == "stale":
        stream = io.BytesIO()
        Image.new("RGB", (220, 170), "red").save(stream, format="PNG", compress_level=1)
        assert stream.getvalue() != rows[0]["binary_content"]
        rows[0]["binary_content"] = stream.getvalue()
    batch = InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist(rows), _metadata=metadata)
    expected = {}

    def parse(image: Image.Image, **_kwargs) -> dict:
        if case == "in_place":
            image.putpixel((0, 0), (0, 255, 0))
        converted = image.convert("RGB")
        if case == "mutated":
            converted.putpixel((0, 0), (0, 255, 0))
        expected["pixels"] = converted.tobytes()
        client._parse_backend(
            converted, prompt="p", stage="crop" if case == "crop" else "fullpage", settings=Settings()
        )
        return PARSED_TABLE

    with http_client(http_endpoint, reuse_encoded_images=True) as client, count_image_saves() as encodes:
        client._parser.parse = parse
        result = client.process(batch)
        assert not result.to_pyarrow().to_pylist()[0]["materialize_error"]
    assert encodes.call_count == (0 if case == "eligible" else 1)
    assert client._custom_metrics["image_reuse_count"] == (1 if case == "eligible" else 0)
    assert client._custom_metrics["image_encode_count"] == encodes.call_count
    assert client._custom_metrics["image_reuse_fallback_count"] == encodes.call_count
    data_url = http_endpoint.requests[-1]["messages"][0]["content"][1]["image_url"]["url"]
    payload = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(payload)) as image:
        assert image.tobytes() == expected["pixels"]
    if case == "eligible":
        assert payload == rows[0]["binary_content"]


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_encoded_image_context_resets_and_input_stream_closes_after_parser_failure(failure: type[BaseException]):
    seen = []

    def parse(image: Image.Image, **_kwargs) -> dict:
        seen.append(image)
        assert inference._PARSE_ENCODED_IMAGE.get() is not None
        msg = "parser failed"
        raise failure(msg)

    client = stubbed_client(parse, reuse_encoded_images=True)
    assert inference._PARSE_ENCODED_IMAGE.get() is None
    with pytest.raises(failure, match="parser failed"):
        client._parse_image(task().to_pyarrow().to_pylist()[0]["binary_content"], True)
    assert inference._PARSE_ENCODED_IMAGE.get() is None
    assert seen[0].fp is None
    assert seen[0]._fp.closed


def test_encoded_image_reuse_does_not_leak_to_unmarked_envelopes(http_endpoint: SimpleNamespace):
    marked = task(("red", "blue"), marked=True)
    unmarked = task(("red", "blue"))
    with http_client(http_endpoint, reuse_encoded_images=True) as client, count_image_saves() as encoded:
        for batch, count in [(marked, 0), (unmarked, 2), (marked, 2)]:
            assert client.process(batch).to_pyarrow().num_rows == 2
            assert encoded.call_count == count


def test_multi_range_batch_preserves_page_outputs_and_request_counts(http_endpoint: SimpleNamespace):
    tasks = [task(("red", "blue"), marked=True), task(("green", "red"), marked=True)]
    with http_client(http_endpoint, reuse_encoded_images=True) as client:
        expected = [client.process(t).to_pyarrow() for t in tasks]
        requests = sorted(http_endpoint.raw)
        client._consume_custom_metrics()
        outputs = client.process_batch(tasks)
        metrics = client._consume_custom_metrics()

    assert [result.to_pyarrow() for result in outputs] == expected
    assert sorted(http_endpoint.raw[len(requests) :]) == requests
    assert metrics["num_requests"] == metrics["image_reuse_count"] == 4
    assert metrics["ranges_per_batch"] == 2


@contextmanager
def hold_red_pages(endpoint: SimpleNamespace) -> Iterator[tuple[threading.Semaphore, threading.Event]]:
    """Block red pages while requests for other colours can finish."""
    arrivals, release = threading.Semaphore(0), threading.Event()

    def hold(seen: tuple) -> None:
        if seen == (255, 0, 0):
            arrivals.release()
            assert release.wait(45)

    serve_colours(endpoint, hold)
    try:
        yield arrivals, release
    finally:
        release.set()


def run_range(client: inference.NemotronParseHTTPClientStage, batch: InterleavedBatch) -> tuple[pa.Table, dict]:
    # Each Ray call owns a copy of the stage, so calls keep separate metrics and share the request pool.
    call = copy.copy(client)
    return call.process(batch).to_pyarrow(), call._consume_custom_metrics()


def test_later_range_finishes_on_released_credits_while_an_earlier_response_is_held(http_endpoint: SimpleNamespace):
    first, later = task(("red", "blue"), marked=True), task(("green", "yellow", "white"), marked=True)
    serve_colours(http_endpoint)
    with http_client(http_endpoint, reuse_encoded_images=True) as unshared:
        expected = [unshared.process(batch).to_pyarrow() for batch in (first, later)]
    requests = sorted(http_endpoint.raw)

    with (
        range_client(http_endpoint) as client,
        ThreadPoolExecutor(1) as calls,
        hold_red_pages(http_endpoint) as (arrivals, release),
    ):
        slow = calls.submit(run_range, client, first)
        assert arrivals.acquire(timeout=10)
        # Blue returned its credit. All three later pages pass through it while red keeps the other.
        finished, metrics = run_range(client, later)
        assert not slow.done()
        release.set()
        earlier, _ = slow.result(10)

    assert [earlier, finished] == expected
    assert sorted(http_endpoint.raw[len(requests) :]) == requests
    assert metrics["ranges_in_flight"] == 2
    assert metrics["num_requests"] == metrics["image_reuse_count"] == 3


@pytest.mark.parametrize(
    ("byte_allowance_pages", "most_pending_pages"),
    [(None, 9), (7, 7)],
    ids=["page-limit", "byte-limit"],
)
def test_ranges_under_pressure_keep_the_request_ceiling_and_pending_limits(
    http_endpoint: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    byte_allowance_pages: int | None,
    most_pending_pages: int,
):
    limit, sizes = 4, (6, 1, 3, 6, 2, 6)
    ranges = [task(("red",) * pages, marked=True) for pages in sizes]
    page_bytes = len(ranges[0].to_pyarrow()["binary_content"][0].as_py())
    if byte_allowance_pages is not None:
        monkeypatch.setattr(inference, "_PENDING_RANGE_BYTES", byte_allowance_pages * page_bytes)
    lock, seen = threading.Lock(), Counter()

    with range_client(http_endpoint, limit) as client, ThreadPoolExecutor(len(ranges)) as calls:
        pool = client._range_requests

        def reply(_colour: tuple) -> None:
            with lock:
                seen["active"] += 1
                for name, value in (
                    ("most_active", seen["active"]),
                    ("most_pages", pool.pending_pages),
                    ("most_bytes", pool.pending_bytes),
                    ("most_ranges", pool.pending_ranges),
                ):
                    seen[name] = max(seen[name], value)
            time.sleep(0.02)
            with lock:
                seen["active"] -= 1

        serve_colours(http_endpoint, reply)
        results = list(calls.map(lambda batch: run_range(client, batch), ranges))
        assert (pool.pending_ranges, pool.pending_pages, pool.pending_bytes) == (0, 0, 0)

    assert [table.num_rows for table, _ in results] == list(sizes)
    assert not any(error for table, _ in results for error in table["materialize_error"].to_pylist())
    assert len(http_endpoint.requests) == sum(sizes)
    # Every credit is used and none is exceeded, across however many ranges hold them.
    assert seen["most_active"] == limit
    assert seen["most_ranges"] > 1
    assert limit < seen["most_pages"] <= most_pending_pages
    assert seen["most_bytes"] <= most_pending_pages * page_bytes


def test_cancelled_range_drains_its_requests_and_returns_its_credits_to_the_next_range(
    http_endpoint: SimpleNamespace,
):
    cancelled, other = task(("red",) * 3, marked=True), task(("green", "blue"), marked=True)
    with (
        range_client(http_endpoint) as client,
        ThreadPoolExecutor(1) as calls,
        hold_red_pages(http_endpoint) as (arrivals, release),
    ):
        pool = client._range_requests
        rows, reuse = client._prepare_task(cancelled)
        doomed = pool.submit(rows, reuse)
        # Confirm both requests reached the server before cancelling either of them.
        for _ in range(2):
            assert arrivals.acquire(timeout=10)
        waiting = calls.submit(run_range, client, other)
        # Both credits are held by red pages the server will not answer, and the third red page waits.
        assert not waiting.done()
        assert pool.pending_pages == 3

        assert doomed.cancel()
        finished, metrics = waiting.result(10)
        assert not release.is_set()

        async def live_tasks() -> int:
            return len(asyncio.all_tasks()) - 1

        # Only the pool's own task remains on its loop: every request of the cancelled range has stopped.
        assert asyncio.run_coroutine_threadsafe(live_tasks(), pool._loop).result(10) == 1
        assert (pool.pending_ranges, pool.pending_pages, pool.pending_bytes) == (0, 0, 0)
        release.set()
        again, _ = run_range(client, cancelled)

    assert finished.num_rows == 2
    assert again.num_rows == 3
    assert metrics["num_requests"] == 2
    assert metrics["num_failed_requests"] == 0
    # Two red requests were in flight when the range was cancelled. Its third page was never sent.
    assert len(http_endpoint.requests) == 2 + 2 + 3


def test_range_contract_failure_is_raised_as_itself_and_spares_the_other_range(http_endpoint: SimpleNamespace):
    broken, other = task(("red", "blue", "white"), marked=True), task(("green",), marked=True)
    red = broken.to_pyarrow()["binary_content"][0].as_py()
    serve_colours(http_endpoint)
    with range_client(http_endpoint) as client:
        parse = client._parse_image

        def refuse_red(image: bytes, *args: bool) -> dict:
            if image == red:
                msg = "runtime request differs"
                raise ExtractionConfigMismatchError(msg)
            return parse(image, *args)

        client._parse_image = refuse_red
        with pytest.raises(ExtractionConfigMismatchError, match="runtime request"):
            run_range(client, broken)
        finished, _ = run_range(client, other)
        assert client._range_requests.pending_pages == 0
    assert finished.num_rows == 1


def test_closed_request_pool_refuses_new_ranges(http_endpoint: SimpleNamespace):
    with range_client(http_endpoint) as client:
        pool = client._range_requests
    with pytest.raises(RuntimeError, match="closed"):
        pool.submit([], False)
    assert not pool._thread.is_alive()


@pytest.mark.parametrize("status", [429, 400])
def test_encoded_image_reuse_preserves_actual_sdk_retry_and_failure(http_endpoint: SimpleNamespace, status: int):
    batch = task(marked=True)
    http_endpoint.statuses = [status, 200]
    with http_client(http_endpoint, reuse_encoded_images=True, max_retries=1, retry_base_delay_s=0) as client:
        rows = client.process(batch).to_pyarrow().to_pylist()
        assert bool(rows[0]["materialize_error"]) is (status == 400)
        if status == 429:
            assert len(http_endpoint.requests) == 2
            assert http_endpoint.requests[0] == http_endpoint.requests[1]
        else:
            assert json.loads(rows[0]["materialize_error"])["type"] == "BadRequestError"
        assert client._custom_metrics["image_reuse_count"] == 1
        assert client._custom_metrics["image_encode_count"] == 0


@pytest.mark.parametrize(
    "value",
    [
        (0, 200),
        (-1, 200),
        (128, 1),
        (128, -2),
        (128,),
        (128, 200, 129),
        (128, 200, -1),
        (128, 200, 1.0),
        (128, 200, True),
        (4, 2, 1, 1),
        (128.0, 200),
        (True, 200),
        "128:200",
        128,
    ],
)
def test_repetition_detection_rejects_settings_a_server_would_ignore_or_refuse(value: object):
    with pytest.raises(ValueError, match="repetition_detection must be"):
        served_client(repetition_detection=value)


@pytest.mark.parametrize(
    "limits", [(1, 8744), (8744, 2), (128, 8744, 0), (10**30, 10**30), (128, 200, 44), (4371, 3, 2915)]
)
def test_repetition_detection_respects_parser_output_budget(limits: tuple[int, ...]):
    client = served_client(repetition_detection=limits)
    with pytest.raises(ValueError, match="parser limit of 8744 tokens"):
        client._parse_generation_config(Settings(), "p", "fullpage")


@pytest.mark.parametrize(
    "limits", [(1, 8743), (8743, 2), (128, 200), (128, 200, 0), (128, 200, 43), (43, 200, 43), (4371, 3, 2914)]
)
def test_repetition_detection_accepts_reachable_limits(limits: tuple[int, ...]):
    client = served_client(repetition_detection=limits)
    generation = client._parse_generation_config(Settings(), "p", "fullpage")
    expected = {"max_pattern_size": limits[0], "min_count": limits[1]}
    if len(limits) == 3:
        expected["min_pattern_size"] = limits[2]
    assert generation.extra_kwargs["extra_body"]["repetition_detection"] == expected


def test_repetition_detection_requires_served_single_mode_with_an_admitted_request():
    for mode in (None, "double", "triple"):
        with pytest.raises(ValueError, match="Repetition detection requires served Parse"):
            served_client(parse_mode=mode, repetition_detection=(128, 200))
    stage = served_client(repetition_detection=[128, 200])
    assert stage.repetition_detection == (128, 200)
    with pytest.raises(ValueError, match="Repetition detection requires served Parse"):
        stage.setup()


def test_repetition_detection_adds_one_field_to_the_request_body_and_nothing_when_unset(
    http_endpoint: SimpleNamespace,
):
    for setting in (None, (128, 200), (128, 200, 1), (128, 200, 8)):
        with http_client(http_endpoint, repetition_detection=setting) as client:
            client.process(task())
        assert client._custom_metrics["repetition_stops"] == 0

    plain, guarded, explicit_one, explicit_eight = http_endpoint.raw
    image_url = http_endpoint.requests[-1]["messages"][0]["content"][1]["image_url"]["url"]
    with http_client(http_endpoint, repetition_detection=(128, 200)) as client:
        for reason, stops in (("length", 0), ("repetition", 1)):
            http_endpoint.outputs[image_url] = (TABLE, reason)
            client.process(task())
            assert client._custom_metrics["repetition_stops"] == stops
    assert plain.endswith(b'"skip_special_tokens":false}')
    assert guarded == plain[:-1] + b',"repetition_detection":{"max_pattern_size":128,"min_count":200}}'
    assert explicit_one == guarded[:-2] + b',"min_pattern_size":1}}'
    assert explicit_eight == guarded[:-2] + b',"min_pattern_size":8}}'


def guard_spec(field: object = None) -> dict:
    properties = {} if field is None else {"repetition_detection": field}
    complete = {"properties": {"max_pattern_size": {}, "min_count": {}}}
    return chat_request_spec(
        "ChatRequest", properties, UnusedRequest={"properties": {"repetition_detection": complete}}
    )


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param({**guard_spec(), "paths": {}}, id="missing-route"),
        pytest.param(guard_spec(), id="unrelated-schema"),
        pytest.param(guard_spec({}), id="empty-field"),
        pytest.param(guard_spec({"properties": {"max_pattern_size": {}}}), id="only-max_pattern_size"),
        pytest.param(guard_spec({"properties": {"min_count": {}}}), id="only-min_count"),
        pytest.param(guard_spec(True), id="boolean-field"),
        pytest.param(guard_spec({"properties": ["max_pattern_size", "min_count"]}), id="properties-list"),
        pytest.param([], id="not-an-object"),
        pytest.param(b"<html>", id="not-json"),
        pytest.param(OSError("schema unavailable"), id="missing-schema"),
    ],
)
def test_repetition_detection_requires_the_chat_request_schema(discovery: Mock, schema: object):
    if not isinstance(schema, OSError):
        schema = io.BytesIO(schema if isinstance(schema, bytes) else json.dumps(schema).encode())
    discovery.side_effect = [schema]
    client = served_client(endpoint="http://gateway/prefix/v1/", repetition_detection=(128, 200))
    with pytest.raises(RuntimeError, match="repetition_detection"):
        client._require_repetition_detection()
    discovery.assert_called_once_with("http://gateway/prefix/openapi.json", timeout=5)


def test_minimum_pattern_requires_the_nested_request_field(discovery: Mock):
    old_params = {"properties": {"max_pattern_size": {}, "min_count": {}}}
    reference = {"$ref": "#/components/schemas/Params"}
    spec = chat_request_spec(
        "ChatRequest",
        {"repetition_detection": {"anyOf": [reference, {"type": "null"}]}},
        Params=old_params,
    )
    discovery.side_effect = lambda *_a, **_k: io.BytesIO(json.dumps(spec).encode())
    served_client(repetition_detection=(128, 200))._require_repetition_detection()
    stage = served_client(repetition_detection=(128, 200, 8))
    with pytest.raises(RuntimeError, match=r"does not declare repetition_detection with .*min_pattern_size"):
        stage._require_repetition_detection()
    old_params["properties"]["min_pattern_size"] = {"type": "integer"}
    stage._require_repetition_detection()
    declared = spec["components"]["schemas"]["ChatRequest"]["properties"]
    for shape in (reference, old_params, {"anyOf": [{"type": "null"}, reference]}):
        declared["repetition_detection"] = shape
        stage._require_repetition_detection()


@pytest.mark.usefixtures("shared_ray_client")
def test_real_ray_data_preserves_png_reuse_and_page_identity(http_endpoint: SimpleNamespace, tmp_path: Path):
    pytest.importorskip("nemotron_parse.inference")
    write_colour_pdf(tmp_path / "two.pdf", ("red", "blue"))

    def ingest(enabled: bool) -> pa.Table:
        results = RayDataExecutor().execute(
            [
                PDFPreprocessStage(pdf_dir=str(tmp_path), retain_failures=True, reuse_encoded_images=enabled),
                served_client(
                    endpoint=http_endpoint.endpoint, inference_batch_size=2, reuse_encoded_images=enabled
                ).with_(num_workers=1),
                NemotronParsePostprocessStage(),
                warn_writer(tmp_path / str(enabled)),
            ],
            initial_tasks=[
                manifest_task(
                    {"file_name": "two.pdf", "selected_page_indices": [1, 0]}, metadata={"source_files": ["two.pdf"]}
                )
            ],
        )
        assert len(results) == 1
        table = pq.read_table(results[0].data[0])
        rows = table.to_pylist()
        assert {row["page_number"] for row in rows if row["modality"] != "document"} >= {0, 1}
        assert not any(row["materialize_error"] for row in rows)
        metrics = results[0]._stage_perf
        # Real transport must preserve the producer marker, rather than quietly encoding again.
        assert any(entry.custom_metrics.get("image_reuse_count", 0) == 2 for entry in metrics) is enabled
        return table

    compare_reuse_modes(http_endpoint, ingest)
    assert len(http_endpoint.requests) == 4


@pytest.fixture
def contracted_client(
    monkeypatch: pytest.MonkeyPatch, extraction_contract: dict
) -> inference.NemotronParseHTTPClientStage:
    settings = parser_stand_in.GenerationSettings(temperature=0.2, max_tokens=8744)
    monkeypatch.setattr(parser_stand_in, "GenerationSettings", lambda: settings)
    monkeypatch.setitem(sys.modules, "nemotron_parse", ModuleType("nemotron_parse"))
    monkeypatch.setitem(sys.modules, "nemotron_parse.inference", parser_stand_in)
    monkeypatch.setattr(inference.NemotronParseHTTPClientStage, "_require_served_model", lambda _self: None)
    monkeypatch.setattr(inference, "parser_package_identity", lambda: TEST_EXTRACTION_CONFIG["parser"])
    extraction_contract["request"] = fullpage_request("served-alias", parser_stand_in.PROMPT, asdict(settings))
    return served_client(
        model_name="served-alias", model_path="/different/immutable/snapshot", extraction_config=extraction_contract
    )


@pytest.mark.parametrize("change", ["parser", "request", "transport"])
def test_changed_effective_settings_fail_before_requests(
    contracted_client: inference.NemotronParseHTTPClientStage, change: str
):
    if change == "parser":
        contracted_client.extraction_config["parser"]["version"] = "wrong"
    elif change == "request":
        contracted_client.extraction_config["request"]["generation"]["temperature"] = 0.9
    else:
        contracted_client.request_timeout_s = 1
    with pytest.raises(ExtractionConfigMismatchError):
        contracted_client.setup()


def test_repetition_detection_is_part_of_the_admitted_request(
    contracted_client: inference.NemotronParseHTTPClientStage,
    monkeypatch: pytest.MonkeyPatch,
):
    check = Mock()
    monkeypatch.setattr(contracted_client, "_require_repetition_detection", check)
    unguarded = copy.deepcopy(contracted_client.extraction_config)
    guarded = copy.deepcopy(unguarded)
    guarded["request"]["generation"]["extra_kwargs"]["extra_body"]["repetition_detection"] = {
        "max_pattern_size": 128,
        "min_count": 200,
    }

    explicit = copy.deepcopy(guarded)
    explicit["request"]["generation"]["extra_kwargs"]["extra_body"]["repetition_detection"]["min_pattern_size"] = 1
    assert len({output_version({"pdf_extraction_config": c}) for c in (unguarded, guarded, explicit)}) == 3

    # Each worker accepts only the contract that records its own setting.
    for setting, admitted, refused in (
        (None, unguarded, guarded),
        ((128, 200), guarded, unguarded),
        ((128, 100), None, guarded),
        ((128, 200, 1), explicit, guarded),
        ((128, 200), None, explicit),
        ((128, 200, 8), None, explicit),
    ):
        contracted_client.repetition_detection = setting
        if admitted is not None:
            contracted_client.extraction_config = copy.deepcopy(admitted)
            contracted_client.setup()
        contracted_client.extraction_config = copy.deepcopy(refused)
        with pytest.raises(ExtractionConfigMismatchError, match="Effective served request"):
            contracted_client.setup()
    assert check.call_count == 2


def test_contract_failure_is_fatal_not_an_ordinary_failed_page(
    monkeypatch: pytest.MonkeyPatch, contracted_client: inference.NemotronParseHTTPClientStage
):
    contracted_client.setup()
    assert contracted_client._parser.model == "served-alias"

    fail = Mock(side_effect=ExtractionConfigMismatchError("runtime request differs"))
    monkeypatch.setattr(contracted_client, "_parse_image", fail)
    monkeypatch.setattr(inference, "AsyncOpenAIClient", lambda **_kwargs: SimpleNamespace())
    with pytest.raises(ExtractionConfigMismatchError, match="runtime request"):
        asyncio.run(contracted_client._parse_pages([{"binary_content": b"unused"}]))


@pytest.mark.parametrize("override", [{"max_tokens": 17}, {"text_in_pic": True}, {"task_prompt": "read this page"}])
def test_served_client_rejects_overrides_owned_by_parser(override: dict):
    with pytest.raises(ValueError, match="model package"):
        served_client(**override)
