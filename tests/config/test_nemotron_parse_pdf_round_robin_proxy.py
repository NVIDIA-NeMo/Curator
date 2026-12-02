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
async def test_proxy_does_not_replay_failed_post():
    calls = []

    async def first(request: web.Request) -> web.Response:
        calls.append(await request.read())
        return web.Response(status=503, text="busy")

    async def second(_request: web.Request) -> web.Response:
        calls.append(b"second")
        return web.Response(text="ok")

    async with proxy_client("POST", "/v1/chat/completions", first, second) as client:
        response = await client.post("/v1/chat/completions", data=b"page")
        assert response.status == 503
        assert calls == [b"page"]
        response = await client.post("/v1/chat/completions", data=b"next")
        assert response.status == 200
        assert calls == [b"page", b"second"]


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


@pytest.mark.anyio
async def test_proxy_does_not_fail_over_after_connection_loss():
    calls = []

    async def disconnect(request: web.Request) -> web.Response:
        calls.append("first")
        request.transport.close()
        return web.Response()

    async def other(_request: web.Request) -> web.Response:
        calls.append("second")
        return web.Response(text="must not replay")

    async with proxy_client("POST", "/v1/chat/completions", disconnect, other) as client:
        response = await client.post("/v1/chat/completions", data=b"one model request")
        assert response.status == 502
        assert calls == ["first"]
