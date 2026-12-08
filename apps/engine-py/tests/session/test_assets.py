"""Tests for shared URL/base64 asset fetching, allowlist, and SSRF guards."""

from __future__ import annotations

import base64

import httpx
import pytest
from _testing import StaticAssetTransport
from conftest import build_engine_test_settings
from metamorph_engine.session.assets import AssetError, AssetLoader


@pytest.mark.asyncio
async def test_base_asset_loader_fetches_and_decodes_base64() -> None:
    payload = b"hello-media-bytes"
    transport = StaticAssetTransport({"https://assets.example.com/file.bin": payload})
    settings = build_engine_test_settings(allowed_asset_hosts="assets.example.com")
    loader = AssetLoader(settings, http_transport=transport)

    fetched = await loader.fetch_url("https://assets.example.com/file.bin", max_bytes=1024)
    assert fetched == payload

    b64_uri = "data:application/octet-stream;base64," + base64.b64encode(payload).decode("ascii")
    assert loader.decode_base64_payload(b64_uri, max_bytes=1024) == payload


@pytest.mark.asyncio
async def test_base_asset_loader_enforces_allowlist_and_limits() -> None:
    settings = build_engine_test_settings(allowed_asset_hosts="cdn.example.com")
    loader = AssetLoader(settings)

    with pytest.raises(AssetError, match="scheme"):
        await loader.fetch_url("file:///etc/passwd", max_bytes=1024)

    with pytest.raises(AssetError, match="ENGINE_ALLOWED_ASSET_HOSTS"):
        await loader.fetch_url("https://evil.example.org/avatar.png", max_bytes=1024)

    oversized_b64 = base64.b64encode(b"x" * 3000).decode("ascii")
    with pytest.raises(AssetError, match="max allowed size"):
        loader.decode_base64_payload(oversized_b64, max_bytes=2048)


@pytest.mark.asyncio
async def test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length() -> None:
    content = b"ok-payload"

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn.example.com" and request.url.path == "/redirect-ssrf":
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            )
        if request.url.host == "cdn.example.com" and request.url.path == "/loop":
            return httpx.Response(302, headers={"Location": "https://cdn.example.com/loop"})
        if request.url.host == "cdn.example.com" and request.url.path == "/bad-cl":
            return httpx.Response(200, headers={"Content-Length": "not-an-int"}, content=content)
        if request.url.host == "cdn.example.com" and request.url.path == "/neg-cl":
            return httpx.Response(200, headers={"Content-Length": "-5"}, content=content)
        if request.url.host == "cdn.example.com" and request.url.path == "/ok-redirect":
            return httpx.Response(302, headers={"Location": "/final.bin"})
        if request.url.host == "cdn.example.com" and request.url.path == "/final.bin":
            return httpx.Response(200, content=content)
        return httpx.Response(404)

    settings = build_engine_test_settings(allowed_asset_hosts="cdn.example.com")
    loader = AssetLoader(settings, http_transport=httpx.MockTransport(_handler))

    with pytest.raises(AssetError, match="ENGINE_ALLOWED_ASSET_HOSTS"):
        await loader.fetch_url("https://cdn.example.com/redirect-ssrf", max_bytes=1024)

    with pytest.raises(AssetError, match="Too many redirects"):
        await loader.fetch_url("https://cdn.example.com/loop", max_bytes=1024)

    with pytest.raises(AssetError, match="Content-Length"):
        await loader.fetch_url("https://cdn.example.com/bad-cl", max_bytes=1024)

    with pytest.raises(AssetError, match="Content-Length"):
        await loader.fetch_url("https://cdn.example.com/neg-cl", max_bytes=1024)

    ok = await loader.fetch_url("https://cdn.example.com/ok-redirect", max_bytes=1024)
    assert ok == content


@pytest.mark.asyncio
async def test_base_asset_loader_resolve_bytes() -> None:
    payload = b"resolved-bytes"
    transport = StaticAssetTransport({"https://cdn.example.com/a.bin": payload})
    settings = build_engine_test_settings(allowed_asset_hosts="cdn.example.com")
    loader = AssetLoader(settings, http_transport=transport)

    assert await loader.resolve_bytes(raw_bytes=payload, max_bytes=64) == payload
    b64 = base64.b64encode(payload).decode("ascii")
    assert await loader.resolve_bytes(b64=b64, max_bytes=64) == payload
    assert await loader.resolve_bytes(url="https://cdn.example.com/a.bin", max_bytes=64) == payload

    with pytest.raises(AssetError, match="exceeds max size"):
        await loader.resolve_bytes(raw_bytes=b"x" * 100, max_bytes=64, label="Ref")

    with pytest.raises(AssetError, match="No ref source provided"):
        await loader.resolve_bytes(max_bytes=64, label="Ref")


@pytest.mark.asyncio
async def test_base_asset_loader_caps_streaming_body_without_content_length() -> None:
    class _ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(10):
                yield b"a" * 300

    async def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_ChunkedStream())

    settings = build_engine_test_settings(allowed_asset_hosts="cdn.example.com")
    loader = AssetLoader(settings, http_transport=httpx.MockTransport(_handler))

    with pytest.raises(AssetError, match="exceeds max allowed size"):
        await loader.fetch_url("https://cdn.example.com/chunked.bin", max_bytes=1024)
