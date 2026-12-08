"""Shared test utilities: Ed25519 keypairs, JWT minting, and fake httpx transports."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PIL import Image


def make_jpeg_bytes(
    *,
    width: int = 64,
    height: int = 48,
    color: tuple[int, int, int] = (100, 140, 220),
) -> bytes:
    """Create an in-memory JPEG image."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def generate_ed25519_keypair() -> tuple[Ed25519PrivateKey, str]:
    """Generate an ephemeral Ed25519 private key and its PEM public key."""
    private_key = Ed25519PrivateKey.generate()
    public_pem = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    return private_key, public_pem


def jwks_for(private_key: Ed25519PrivateKey, kid: str = "key-1") -> dict[str, Any]:
    """Build a JWKS payload containing the Ed25519 public key for `kid`."""
    raw = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    x = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    return {"keys": [{"kty": "OKP", "crv": "Ed25519", "alg": "EdDSA", "kid": kid, "x": x}]}


def mint_jwt(
    private_key: Ed25519PrivateKey,
    *,
    kid: str | None = "key-1",
    sub: str = "user-1",
    aud: str | None = "inst-1",
    iss: str | None = None,
    modalities: list[str] | None = None,
    exp_offset_s: int = 300,
) -> str:
    """Mint an EdDSA JWT matching the apps/api contract."""
    now = int(time.time())
    payload: dict[str, Any] = {
        "sub": sub,
        "iat": now,
        "exp": now + exp_offset_s,
    }
    if aud is not None:
        payload["aud"] = aud
    if iss is not None:
        payload["iss"] = iss
    if modalities is not None:
        payload["modalities"] = modalities
    headers = {"kid": kid} if kid is not None else None
    return jwt.encode(payload, private_key, algorithm="EdDSA", headers=headers)


@dataclass
class RecordedWebhook:
    """Captured lifecycle webhook call."""

    url: str
    headers: dict[str, str]
    body: bytes
    payload: dict[str, Any]


@dataclass
class WebhookRecorder(httpx.AsyncBaseTransport):
    """Fake httpx transport capturing signed lifecycle webhooks."""

    secret: str | None = None
    events: list[RecordedWebhook] = field(default_factory=list)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = request.content
        headers = {k.lower(): v for k, v in request.headers.items()}
        payload = json.loads(body.decode("utf-8"))
        if self.secret is not None:
            sig = headers.get("x-metamorph-signature")
            expected = (
                "sha256=" + hmac.new(self.secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
            )
            assert sig == expected, f"Invalid webhook signature: {sig} != {expected}"
        self.events.append(
            RecordedWebhook(
                url=str(request.url),
                headers=headers,
                body=body,
                payload=payload,
            )
        )
        return httpx.Response(200, json={"ok": True})


class StaticAssetTransport(httpx.AsyncBaseTransport):
    """Fake httpx transport serving fixed binary assets by URL."""

    def __init__(self, assets: dict[str, bytes]) -> None:
        self._assets = assets

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url not in self._assets:
            return httpx.Response(404)
        data = self._assets[url]
        return httpx.Response(
            200,
            content=data,
            headers={"content-length": str(len(data))},
        )
