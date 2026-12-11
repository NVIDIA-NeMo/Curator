# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import contextlib
import copy
import importlib
import importlib.util
import json
import os
import shutil
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def single_pdf_manifest(tmp_path: Path) -> Path:
    from tests.stages.interleaved.pdf.nemotron_parse.utils import pdf, write_manifest

    return write_manifest(tmp_path, [pdf("a.pdf")])


@pytest.fixture
def extraction_contract() -> dict:
    from tests.stages.interleaved.pdf.nemotron_parse.utils import TEST_EXTRACTION_CONFIG

    return copy.deepcopy(TEST_EXTRACTION_CONFIG)


@pytest.fixture
def parse_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """Yield ``nemotron_parse.inference``, or a stand-in where a test checks only Curator's transport and rows."""
    stand_in = importlib.util.find_spec("nemotron_parse") is None
    if stand_in:
        root = tmp_path / "parser"
        (root / "nemotron_parse").mkdir(parents=True)
        (root / "nemotron_parse" / "__init__.py").touch()
        shutil.copy(Path(__file__).with_name("parser_stand_in.py"), root / "nemotron_parse" / "inference.py")
        (root / "nemotron_parse-0.dist-info").mkdir()
        (root / "nemotron_parse-0.dist-info" / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: nemotron-parse\nVersion: 0\n"
        )
        monkeypatch.syspath_prepend(root)
        # Ray workers resolve the package from an environment they are given, not from this process.
        monkeypatch.setenv("PYTHONPATH", str(root), prepend=os.pathsep)
    yield importlib.import_module("nemotron_parse.inference")
    if stand_in:
        del sys.modules["nemotron_parse.inference"], sys.modules["nemotron_parse"]


@pytest.fixture
def write_pdf_jsonl(tmp_path: Path) -> Callable[[list[bytes]], tuple[Path, list[int]]]:
    def write(documents: list[bytes]) -> tuple[Path, list[int]]:
        path = tmp_path / "data.jsonl"
        offsets = []
        with path.open("wb") as stream:
            for pdf in documents:
                offsets.append(stream.tell())
                stream.write(json.dumps({"content": base64.b64encode(pdf).decode("ascii")}).encode() + b"\n")
        return path, offsets

    return write


@pytest.fixture
def rendered_pdfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable:
    """Read named source files normally and return the requested synthetic raster results."""
    from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage

    def stage(documents: dict, **options) -> PDFPreprocessStage:
        for name in documents:
            (tmp_path / name).write_bytes(name.encode())
        producer = PDFPreprocessStage(pdf_dir=str(tmp_path), **options)
        monkeypatch.setattr(producer, "_render_with_timeout", lambda _data, name, *_args, **_kw: documents[name])
        return producer

    return stage


@pytest.fixture
def http_endpoint():
    """Exercise real SDK sockets, response decoding, retries and keep-alive."""
    from tests.stages.interleaved.pdf.nemotron_parse.utils import TABLE, chat_request_spec

    state = SimpleNamespace(
        requests=[],
        raw=[],
        statuses=[],
        outputs={},
        respond=None,
        entered=threading.Event(),
        release=threading.Event(),
    )
    state.release.set()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send_json(self, value: dict, status: int = 200) -> None:
            payload = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            if self.command == "POST":
                self.send_header("Retry-After", "0.01")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path == "/openapi.json":
                params = {"$ref": "#/components/schemas/RepetitionDetectionParams"}
                value = chat_request_spec(
                    "ChatCompletionRequest",
                    {"repetition_detection": {"anyOf": [params, {"type": "null"}]}},
                    RepetitionDetectionParams={
                        "properties": {"max_pattern_size": {}, "min_count": {}, "min_pattern_size": {}}
                    },
                )
            else:
                value = {"data": [{"id": "served", "object": "model"}]}
            self.send_json(value)

        def do_POST(self) -> None:
            data = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.loads(data)
            state.requests.append(body)
            state.raw.append(data)
            state.entered.set()
            state.release.wait(timeout=5)
            status = state.statuses.pop(0) if state.statuses else 200
            image_url = body["messages"][0]["content"][1]["image_url"]["url"]
            output, finish_reason = state.outputs.get(image_url, (TABLE, "stop"))
            if state.respond is not None:
                status, output = state.respond(image_url)
            if status == 200:
                message = {"role": "assistant", "content": output}
                response = {
                    "id": "test-completion",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "served",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
                }
            else:
                detail, code = ("rate limited", "rate_limit") if status == 429 else ("bad request", "invalid_request")
                response = {"error": {"message": detail, "type": code, "code": code}}
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.send_json(response, status)

        def log_message(self, *_args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    state.endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield state
    finally:
        state.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
