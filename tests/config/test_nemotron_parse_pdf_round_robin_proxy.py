# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Verify proxy routing, payload preservation and deadlines over local HTTP."""

import asyncio
import gzip
from contextlib import AsyncExitStack, asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from tutorials.interleaved.nemotron_parse_pdf.round_robin_proxy import create_app


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@asynccontextmanager
async def proxy_client(method: str, path: str, *handlers, **options):
    """Exercise one proxy with an independently bound upstream for each handler."""
    async with AsyncExitStack() as stack:
        urls = []
        for handler in handlers:
            upstream = web.Application()
            upstream.router.add_route(method, path, handler)
            server = await stack.enter_async_context(TestServer(upstream))
            urls.append(str(server.make_url("")))
        async with TestClient(TestServer(create_app(urls, **options))) as client:
            yield client


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("disconnect", "expected_status"), [(False, 503), (True, 502)], ids=["busy", "connection-lost"]
)
async def test_proxy_does_not_replay_failed_post(disconnect: bool, expected_status: int):
    calls = []

    async def first(request: web.Request) -> web.Response:
        calls.append(("first", await request.read()))
        if disconnect:
            request.transport.close()
            return web.Response()
        return web.Response(status=503, text="busy")

    async def second(request: web.Request) -> web.Response:
        calls.append(("second", await request.read()))
        return web.Response(text="ok")

    async with proxy_client("POST", "/v1/chat/completions", first, second) as client:
        response = await client.post("/v1/chat/completions", data=b"page")
        assert response.status == expected_status
        assert calls == [("first", b"page")]
        response = await client.post("/v1/chat/completions", data=b"next")
        assert response.status == 200
        assert calls == [("first", b"page"), ("second", b"next")]


@pytest.mark.anyio
async def test_proxy_preserves_encoded_response():
    async def encoded(_request: web.Request) -> web.Response:
        return web.Response(body=gzip.compress(b"original response"), headers={"Content-Encoding": "gzip"})

    async with proxy_client("GET", "/v1/models", encoded) as client:
        response = await client.get("/v1/models")
        assert await response.read() == b"original response"


@pytest.mark.anyio
async def test_proxy_timeout_is_bounded():
    async def slow(_request: web.Request) -> web.Response:
        await asyncio.sleep(0.1)
        return web.Response(text="late")

    async with proxy_client("GET", "/health", slow, request_timeout_s=0.01) as client:
        response = await client.get("/health")
        assert response.status == 504
