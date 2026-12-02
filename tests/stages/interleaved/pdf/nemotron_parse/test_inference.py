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
import io
import json
import urllib.error
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.stages.interleaved.pdf.nemotron_parse import inference
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import PNG_METADATA_KEY, png_batch_provenance
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import image_to_bytes
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import InterleavedBatch
from tests.stages.interleaved.pdf.nemotron_parse._page_budget_helpers import (
    TABLE,
    chat_request_spec,
    manifest_task,
    teardown_after,
    warn_writer,
)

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
    "tail", [(), (3, 1.0, 4, 8192, (2048, 1664), "legacy", Resources(cpus=2))], ids=["short", "full"]
)
def test_added_options_do_not_rebind_positional_client_arguments(tail: tuple):
    stage = inference.NemotronParseHTTPClientStage(
        "http://unused/v1", "served", None, True, "custom prompt", 120.0, *tail
    )
    assert stage.text_in_pic
    assert stage.task_prompt == "custom prompt"
    assert stage.request_timeout_s == 120.0
    assert stage.parse_mode is None
    assert stage.extraction_config is None
    if tail:
        assert stage.name == "legacy"
        assert stage.resources.cpus == 2


@pytest.fixture(autouse=True)
def served_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        inference.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b'{"data": [{"id": "served"}]}')
    )


@dataclass(frozen=True)
class Settings:
    temperature: float = 0.0
    top_k: int = 1
    max_tokens: int = 8744


@dataclass
class StubParser:
    """Replaces the optional package where a test checks only Curator's transport and rows."""

    parse: Callable[..., dict]

    def close(self) -> None:
        pass


def fullpage_stub(stage: inference.NemotronParseHTTPClientStage) -> StubParser:
    return StubParser(
        lambda image, **_: {
            **PARSED_TABLE,
            **stage._parse_backend(image, prompt="p", stage="fullpage", settings=Settings()),
        }
    )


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
    rows = []
    for index, color in enumerate(colors):
        image = Image.new("RGB", (220, 170), color)
        rows.append(
            {
                "sample_id": "pdf",
                "pdf_name": "pdf.pdf",
                "url": "source",
                "position": index,
                "page_number": index,
                "modality": "page_image",
                "binary_content": image_to_bytes(image),
                "content_type": "image/png",
                "text_content": "",
                "materialize_error": None,
            }
        )
    metadata = {PNG_METADATA_KEY: png_batch_provenance(row["binary_content"] for row in rows)} if marked else {}
    return InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist(rows), _metadata=metadata)


@pytest.mark.parametrize("retain_failures", [False, True])
def test_served_composition_requires_physical_page_identity(monkeypatch: pytest.MonkeyPatch, retain_failures: bool):
    producer = PDFPreprocessStage(retain_failures=retain_failures)
    images = [Image.new("RGB", (37, 29), color) for color in ("red", "blue")]
    monkeypatch.setattr(producer, "_get_pdf_bytes", lambda *_args, **_kwargs: b"pdf")
    monkeypatch.setattr(producer, "_render_with_timeout", lambda *_args: images)
    batch = producer.process(manifest_task({"file_name": "pages.pdf", "url": "source"}))
    calls = []

    def parse(image: Image.Image, **_kwargs) -> dict:
        calls.append(image.size)
        return PARSED_TABLE

    client = served_client()
    client._parser = StubParser(parse)
    if not retain_failures:
        with pytest.raises(ValueError, match="retain_failures=True"):
            client.process(batch)
        assert calls == []
        return
    result = NemotronParsePostprocessStage().process(client.process(batch)).to_pyarrow().to_pylist()
    assert len(calls) == 2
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
    with teardown_after(stage):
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


def failed_sibling(stage: inference.NemotronParseHTTPClientStage) -> dict:
    """Parse the red and blue pages, checking the surviving table beside the failed page."""
    with teardown_after(stage):
        parsed = stage.process(task(("red", "blue")))
        rows = NemotronParsePostprocessStage().process(parsed).to_pyarrow().to_pylist()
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

    async def query(**kwargs) -> SimpleNamespace:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        assert kwargs["messages"][0]["content"][0]["text"].endswith("<predict_text_in_pic>")
        assert kwargs["generation_config"].temperature == 0.2
        return table_completion()

    transport = mock_transport(monkeypatch, query)
    stage = served_client(inference_batch_size=2, max_retries=7, request_timeout_s=91)
    stage.setup()
    with teardown_after(stage):
        result = stage.process(task(("red", "blue", "green", "yellow")))
        assert result.to_pyarrow().num_rows == 4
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
    stage = served_client(inference_batch_size=32)
    stage._parser = fullpage_stub(stage)
    with teardown_after(stage):
        pages = task(("red",) * 32).to_pyarrow().to_pylist()
        rows = asyncio.run(asyncio.wait_for(stage._parse_pages(pages), timeout=30))
    assert len(rows) == 32
    assert not any(row["materialize_error"] for row in rows)


def test_prior_render_failure_is_not_sent_to_model():
    rows = task().to_pyarrow().to_pylist()
    rows[0]["binary_content"] = None
    rows[0]["materialize_error"] = json.dumps({"stage": "render_pdf", "message": "bad page"})
    stage = served_client()
    stage._parser = StubParser(lambda *_a, **_k: pytest.fail("must not infer a render failure"))
    with teardown_after(stage):
        batch = stage.process(InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist(rows)))
        metadata, failed = NemotronParsePostprocessStage().process(batch).to_pyarrow().to_pylist()
        assert (metadata["position"], metadata["modality"], metadata["materialize_error"]) == (-1, "metadata", None)
        assert (failed["position"], failed["modality"], failed["page_number"]) == (0, "text", 0)
        assert failed["materialize_error"] == rows[0]["materialize_error"]


@pytest.mark.parametrize("failure_stage", ["fullpage", "detection", "crop"])
def test_each_generation_stage_failure_has_one_error_row(failure_stage: str):
    calls = []

    def backend(_image: Image.Image, *, stage: str, **_kwargs) -> dict:
        calls.append(stage)
        return {"raw_out": TABLE, "finish_reason": "length" if stage == failure_stage else "stop"}

    stage = real_parser(backend, "triple")
    with teardown_after(stage):
        batch = stage.process(task())
        _, failed = NemotronParsePostprocessStage().process(batch).to_pyarrow().to_pylist()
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

    stage = served_client()
    stage._parser = StubParser(parse)
    assert failed_sibling(stage)["type"] == "APIStatusError"


def test_endpoint_must_list_served_model(monkeypatch: pytest.MonkeyPatch):
    calls = []

    def refuse(url: str, **_kwargs) -> None:
        calls.append(url)
        reason = "refused"
        raise urllib.error.URLError(reason)

    stage = served_client(endpoint="http://unused/v1/", max_retries=1, retry_base_delay_s=0)
    stage._require_served_model()
    monkeypatch.setattr(
        inference.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b'{"data": [{"id": "other"}]}')
    )
    with pytest.raises(RuntimeError, match=r"does not serve 'served'; it serves \['other'\]"):
        stage._require_served_model()
    monkeypatch.setattr(inference.urllib.request, "urlopen", refuse)
    with pytest.raises(RuntimeError, match="Cannot list models at http://unused/v1/models"):
        stage._require_served_model()
    assert calls == ["http://unused/v1/models"] * 2


def test_malformed_output_keeps_raw_response_and_physical_error_row():
    stage = served_client()
    stage._parser = StubParser(lambda *_a, **_k: {"raw_out": "<x_0.1>unfinished map labels", "blocks": []})
    with teardown_after(stage):
        batch = stage.process(task())
        rows = NemotronParsePostprocessStage().process(batch).to_pyarrow().to_pylist()
        failed = [row for row in rows if row["materialize_error"]]
        assert len(failed) == 1
        assert failed[0]["page_number"] == 0
        error = json.loads(failed[0]["materialize_error"])
        assert error["type"] == "NoDecodedBlocks"
        assert error["raw_response"]["raw_out"] == "<x_0.1>unfinished map labels"
        assert stage._custom_metrics["num_valid_pages"] == 0
        assert stage._custom_metrics["num_error_pages"] == 1


def request_metrics(
    mode: str, stages: tuple[str, ...], response: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> tuple[InterleavedBatch, dict]:
    client = served_client(parse_mode=mode)
    monkeypatch.setattr(inference, "AsyncOpenAIClient", lambda **_: SimpleNamespace(query_model_response=response))

    def parse(image: Image.Image, **_kwargs) -> dict:
        for name in stages:
            client._parse_backend(image, prompt="p", stage=name, settings=Settings())
        return PARSED_TABLE

    client._parser = StubParser(parse)
    with teardown_after(client):
        return client.process(task()), client._custom_metrics


@pytest.mark.parametrize(("mode", "stages"), MODE_STAGES)
def test_served_metrics_count_every_stage_response(
    monkeypatch: pytest.MonkeyPatch, mode: str, stages: tuple[str, ...]
):
    response = AsyncMock(return_value=table_completion())
    result, metrics = request_metrics(mode, stages, response, monkeypatch)
    assert "_parse_metrics" not in result.to_pyarrow().column_names
    assert metrics["num_valid_pages"] == 1
    assert metrics["num_requests"] == len(stages)
    assert metrics["total_prompt_tokens"] == 2 * len(stages)
    assert metrics["total_output_tokens"] == 3 * len(stages)


def test_failed_page_keeps_prior_request_usage_and_raw_response(monkeypatch: pytest.MonkeyPatch):
    response = AsyncMock(side_effect=[table_completion(), RuntimeError("crop connection failed")])
    result, metrics = request_metrics("double", ("fullpage", "crop"), response, monkeypatch)
    error = json.loads(result.to_pyarrow().to_pylist()[0]["materialize_error"])
    assert error["requests"][0]["raw_out"] == TABLE
    assert metrics["num_requests"] == 2
    assert metrics["num_failed_requests"] == 1
    assert metrics["total_output_tokens"] == 3
    assert metrics["num_valid_pages"] == 0


def _http_stage(endpoint: str = "http://unused/v1", **kwargs) -> inference.NemotronParseHTTPClientStage:
    stage = served_client(endpoint=endpoint, inference_batch_size=2, request_timeout_s=2, **kwargs)
    stage._parser = fullpage_stub(stage)
    return stage


def test_reused_producer_pngs_preserve_actual_sdk_parser_and_parquet(
    http_endpoint: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    pytest.importorskip("nemotron_parse.inference")
    images = {
        "alpha.pdf": [Image.new("RGB", (37, 29), color) for color in ("red", "blue")],
        "beta.pdf": [Image.frombytes("RGB", (31, 23), bytes((i * 17) % 256 for i in range(31 * 23 * 3)))],
    }
    outputs, requests, encode_counts = [], [], []
    for enabled in (False, True):
        producer = PDFPreprocessStage(retain_failures=True, reuse_encoded_images=enabled)
        monkeypatch.setattr(producer, "_get_pdf_bytes", lambda name, *_args, **_kwargs: name.encode())
        monkeypatch.setattr(producer, "_render_with_timeout", lambda _data, name, *_args: images[name])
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
        client.setup()
        start = len(http_endpoint.requests)
        with teardown_after(client):
            with count_image_saves() as encoded:
                inferred = client.process(batch)
            encode_counts.append(encoded.call_count)
            projected = NemotronParsePostprocessStage().process(inferred)
            table = projected.to_pyarrow()
            writer = warn_writer(tmp_path / str(enabled), schema=table.schema)
            written = writer.process(projected)
            outputs.append(pq.read_table(written.data[0]))
            requests.append(
                sorted(http_endpoint.requests[start:], key=lambda request: json.dumps(request, sort_keys=True))
            )
        assert inference._PARSE_ENCODED_IMAGE.get() is None
    assert encode_counts == [3, 0]
    assert requests[0] == requests[1]
    assert outputs[0].equals(outputs[1])
    failed = [(row["pdf_name"], row["page_number"]) for row in outputs[1].to_pylist() if row["materialize_error"]]
    assert sorted(failed) == [("alpha.pdf", 0), ("beta.pdf", 0)]
    assert any(row["pdf_name"] == "alpha.pdf" and row["page_number"] == 1 for row in outputs[1].to_pylist())


@pytest.mark.parametrize(
    "case", ["eligible", "missing", "unknown", "stale", "rgba", "metadata", "mutated", "in_place", "crop"]
)
def test_encoded_image_reuse_falls_back_without_changing_request_pixels(http_endpoint: SimpleNamespace, case: str):
    batch = task()
    rows = batch.to_pyarrow().to_pylist()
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
    client = _http_stage(http_endpoint.endpoint, reuse_encoded_images=True)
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

    client._parser = StubParser(parse)
    with count_image_saves() as encodes, teardown_after(client):
        result = client.process(batch)
        assert not result.to_pyarrow().to_pylist()[0]["materialize_error"]
    assert encodes.call_count == (0 if case == "eligible" else 1)
    assert client._custom_metrics["image_reuse_count"] == (1 if case == "eligible" else 0)
    assert client._custom_metrics["image_encode_count"] == encodes.call_count
    assert client._custom_metrics["image_reuse_fallback_count"] == encodes.call_count
    data_url = http_endpoint.requests[-1]["messages"][0]["content"][1]["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as image:
        assert image.tobytes() == expected["pixels"]
    if case == "eligible":
        assert base64.b64decode(data_url.split(",", 1)[1]) == rows[0]["binary_content"]


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_encoded_image_context_resets_and_input_stream_closes_after_parser_failure(failure: type[BaseException]):
    client = served_client(reuse_encoded_images=True)
    seen = []

    def parse(image: Image.Image, **_kwargs) -> dict:
        seen.append(image)
        assert inference._PARSE_ENCODED_IMAGE.get() is not None
        msg = "parser failed"
        raise failure(msg)

    client._parser = StubParser(parse)
    assert inference._PARSE_ENCODED_IMAGE.get() is None
    with pytest.raises(failure, match="parser failed"):
        client._parse_image(task().to_pyarrow().to_pylist()[0]["binary_content"], True)
    assert inference._PARSE_ENCODED_IMAGE.get() is None
    assert seen[0].fp is None
    assert seen[0]._fp.closed


def test_encoded_image_reuse_does_not_leak_to_unmarked_envelopes(http_endpoint: SimpleNamespace):
    marked = task(("red", "blue"), marked=True)
    client = _http_stage(http_endpoint.endpoint, reuse_encoded_images=True)
    unmarked = task(("red", "blue"))
    with count_image_saves() as encoded, teardown_after(client):
        for batch, count in [(marked, 0), (unmarked, 2), (marked, 2)]:
            assert client.process(batch).to_pyarrow().num_rows == 2
            assert encoded.call_count == count


@pytest.mark.parametrize("status", [429, 400])
def test_encoded_image_reuse_preserves_actual_sdk_retry_and_failure(http_endpoint: SimpleNamespace, status: int):
    batch = task(marked=True)
    http_endpoint.statuses = [status, 200]
    client = _http_stage(
        http_endpoint.endpoint,
        reuse_encoded_images=True,
        max_retries=1,
        retry_base_delay_s=0,
    )
    with teardown_after(client):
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
        _http_stage(repetition_detection=value)


@pytest.mark.parametrize(
    "limits", [(1, 8744), (8744, 2), (128, 8744, 0), (10**30, 10**30), (128, 200, 44), (4371, 3, 2915)]
)
def test_repetition_detection_respects_parser_output_budget(limits: tuple[int, ...]):
    client = _http_stage(repetition_detection=limits)
    with pytest.raises(ValueError, match="parser limit of 8744 tokens"):
        client._parse_generation_config(Settings())


@pytest.mark.parametrize(
    "limits", [(1, 8743), (8743, 2), (128, 200), (128, 200, 0), (128, 200, 43), (43, 200, 43), (4371, 3, 2914)]
)
def test_repetition_detection_accepts_reachable_limits(limits: tuple[int, ...]):
    client = _http_stage(repetition_detection=limits)
    generation = client._parse_generation_config(Settings())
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
        client = _http_stage(http_endpoint.endpoint, repetition_detection=setting)
        with teardown_after(client):
            client.process(task())
        assert client._custom_metrics["repetition_stops"] == 0

    plain, guarded, explicit_one, explicit_eight = http_endpoint.raw
    image_url = http_endpoint.requests[-1]["messages"][0]["content"][1]["image_url"]["url"]
    client = _http_stage(http_endpoint.endpoint, repetition_detection=(128, 200))
    with teardown_after(client):
        for reason, stops in (("length", 0), ("repetition", 1)):
            http_endpoint.outputs[image_url] = (TABLE, reason)
            client.process(task())
            assert client._custom_metrics["repetition_stops"] == stops
    assert plain.endswith(b'"skip_special_tokens":false}')
    assert guarded == plain[:-1] + b',"repetition_detection":{"max_pattern_size":128,"min_count":200}}'
    assert explicit_one == guarded[:-2] + b',"min_pattern_size":1}}'
    assert explicit_eight == guarded[:-2] + b',"min_pattern_size":8}}'


@pytest.mark.parametrize(
    "schema_case",
    [
        "missing-route",
        "unrelated-schema",
        "empty-field",
        "only-max_pattern_size",
        "only-min_count",
        "boolean-field",
        "properties-list",
        "not-an-object",
        "not-json",
        "missing-schema",
    ],
)
def test_repetition_detection_requires_the_chat_request_schema(monkeypatch: pytest.MonkeyPatch, schema_case: str):
    stage = _http_stage("http://gateway/prefix/v1/", repetition_detection=(128, 200))
    requested = []
    spec = chat_request_spec(
        "ChatRequest",
        {},
        UnusedRequest={
            "properties": {"repetition_detection": {"properties": {"max_pattern_size": {}, "min_count": {}}}}
        },
    )
    if schema_case == "missing-route":
        spec["paths"].clear()
    chat = spec["components"]["schemas"]["ChatRequest"]["properties"]
    if schema_case == "empty-field":
        chat["repetition_detection"] = {}
    if schema_case.startswith("only-"):
        chat["repetition_detection"] = {"properties": {schema_case.removeprefix("only-"): {}}}
    if schema_case == "boolean-field":
        chat["repetition_detection"] = True
    if schema_case == "properties-list":
        chat["repetition_detection"] = {"properties": ["max_pattern_size", "min_count"]}
    if schema_case == "not-an-object":
        spec = []

    def get(url: str, **_kwargs) -> io.BytesIO:
        requested.append(url)
        if schema_case == "missing-schema":
            msg = "schema unavailable"
            raise OSError(msg)
        return io.BytesIO(b"<html>" if schema_case == "not-json" else json.dumps(spec).encode())

    monkeypatch.setattr(inference.urllib.request, "urlopen", get)
    with pytest.raises(RuntimeError, match="repetition_detection"):
        stage._require_repetition_detection()
    assert requested == ["http://gateway/prefix/openapi.json"]


def test_minimum_pattern_requires_the_nested_request_field(monkeypatch: pytest.MonkeyPatch):
    old_params = {"properties": {"max_pattern_size": {}, "min_count": {}}}
    reference = {"$ref": "#/components/schemas/Params"}
    spec = chat_request_spec(
        "ChatRequest",
        {"repetition_detection": {"anyOf": [reference, {"type": "null"}]}},
        Params=old_params,
    )
    monkeypatch.setattr(inference.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(json.dumps(spec).encode()))
    _http_stage(repetition_detection=(128, 200))._require_repetition_detection()
    stage = _http_stage(repetition_detection=(128, 200, 8))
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
    document = io.BytesIO()
    images = [Image.new("RGB", (37, 29), color) for color in ("red", "blue")]
    images[0].save(document, format="PDF", save_all=True, append_images=images[1:])
    (tmp_path / "two.pdf").write_bytes(document.getvalue())
    outputs, requests = [], []
    for enabled in (False, True):
        start = len(http_endpoint.requests)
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
        outputs.append(table)
        requests.append(
            sorted(http_endpoint.requests[start:], key=lambda request: json.dumps(request, sort_keys=True))
        )
        rows = table.to_pylist()
        assert {row["page_number"] for row in rows if row["modality"] != "document"} >= {0, 1}
        assert not any(row["materialize_error"] for row in rows)
        metrics = results[0]._stage_perf
        # Real transport must preserve the producer marker, rather than quietly encoding again.
        assert any(entry.custom_metrics.get("image_reuse_count", 0) == 2 for entry in metrics) is enabled
    assert len(requests[0]) == len(requests[1]) == 2
    assert requests[0] == requests[1]
    assert outputs[0].equals(outputs[1])
