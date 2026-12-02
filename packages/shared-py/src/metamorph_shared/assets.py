"""Shared reference asset URL/base64 fetching, SSRF checks, and bounded upload helpers."""

from __future__ import annotations

import base64
import binascii
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import UploadFile

from metamorph_shared.config import BaseEngineSettings


class AssetError(ValueError):
    """Raised when a reference image or audio asset is invalid or fails to load."""


class BaseAssetLoader:
    """Async loader & validator for URL and base64 reference assets."""

    def __init__(
        self,
        settings: BaseEngineSettings,
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._http_transport = http_transport

    def validate_url(self, url: str) -> str:
        """Verify URL uses http/https and satisfies `allowed_asset_hosts` when configured."""
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
            raise AssetError(f"Invalid asset URL scheme or host: {url!r}")
        allowlist = self._settings.allowed_asset_hosts_set
        if allowlist and parsed.hostname.lower() not in allowlist:
            raise AssetError(
                f"Asset host {parsed.hostname!r} is not in ENGINE_ALLOWED_ASSET_HOSTS."
            )
        return url.strip()

    async def fetch_url(self, url: str, max_bytes: int) -> bytes:
        """Download an HTTP/HTTPS asset enforcing timeout, redirect SSRF checks, and max size."""
        current_url = self.validate_url(url)
        client_kwargs: dict[str, Any] = {
            "timeout": self._settings.asset_download_timeout_s,
            "follow_redirects": False,
        }
        if self._http_transport is not None:
            client_kwargs["transport"] = self._http_transport

        max_redirects = 5
        chunks: list[bytes] = []
        total = 0
        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                for _ in range(max_redirects + 1):
                    async with client.stream("GET", current_url) as response:
                        if (
                            response.status_code in {301, 302, 303, 307, 308}
                            and "location" in response.headers
                        ):
                            next_url = str(response.url.join(response.headers["location"]))
                            current_url = self.validate_url(next_url)
                            continue
                        response.raise_for_status()
                        content_length = response.headers.get("content-length")
                        if content_length is not None:
                            try:
                                declared_len = int(content_length)
                            except ValueError as exc:
                                msg = f"Invalid Content-Length header: {content_length!r}"
                                raise AssetError(msg) from exc
                            if declared_len < 0:
                                raise AssetError(
                                    f"Invalid negative Content-Length header: {content_length!r}"
                                )
                            if declared_len > max_bytes:
                                msg = (
                                    "Asset exceeds max allowed size "
                                    f"({declared_len} > {max_bytes} bytes)."
                                )
                                raise AssetError(msg)
                        async for chunk in response.aiter_bytes():
                            total += len(chunk)
                            if total > max_bytes:
                                raise AssetError(
                                    f"Asset exceeds max allowed size ({max_bytes} bytes)."
                                )
                            chunks.append(chunk)
                        return b"".join(chunks)
                raise AssetError("Too many redirects fetching reference asset.")
        except AssetError:
            raise
        except httpx.HTTPError as exc:
            raise AssetError(f"Failed to fetch reference asset from URL: {exc}") from exc

    @staticmethod
    def decode_base64_payload(value: str, max_bytes: int) -> bytes:
        """Decode raw or data-URI base64 bytes while enforcing max payload size."""
        raw_b64 = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
        raw_b64 = raw_b64.strip()
        # Base64 expands 3 bytes into 4 chars.
        if (len(raw_b64) * 3) // 4 > max_bytes + 4:
            raise AssetError(f"Base64 payload exceeds max allowed size ({max_bytes} bytes).")
        try:
            decoded = base64.b64decode(raw_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise AssetError(f"Invalid base64 asset payload: {exc}") from exc
        if len(decoded) > max_bytes:
            raise AssetError(f"Decoded asset exceeds max allowed size ({max_bytes} bytes).")
        return decoded

    async def resolve_bytes(
        self,
        *,
        url: str | None = None,
        b64: str | None = None,
        raw_bytes: bytes | None = None,
        max_bytes: int,
        label: str = "Reference asset",
    ) -> bytes:
        """Resolve asset bytes from `raw_bytes`, `b64`, or `url` while enforcing `max_bytes`."""
        if raw_bytes is not None:
            if len(raw_bytes) > max_bytes:
                raise AssetError(f"{label} exceeds max size ({max_bytes} bytes).")
            return raw_bytes
        if b64 is not None:
            return self.decode_base64_payload(b64, max_bytes)
        if url is not None:
            return await self.fetch_url(url, max_bytes)
        raise AssetError(f"No {label.lower()} source provided.")


async def read_upload_bounded(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    """Read an uploaded multipart file in chunks, rejecting oversized payloads early."""
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(65536):
        total += len(chunk)
        if total > max_bytes:
            raise AssetError(f"Uploaded {label} exceeds max allowed size ({max_bytes} bytes).")
        chunks.append(chunk)
    return b"".join(chunks)
