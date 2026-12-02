"""Shared pytest fixtures and synthetic image builders for engine-video-py."""

from __future__ import annotations

import io
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from metamorph_engine_video.config import VideoEngineSettings
from metamorph_shared.testing import generate_ed25519_keypair, jwks_for
from PIL import Image


@pytest.fixture
def jwks_signer(monkeypatch: pytest.MonkeyPatch) -> Ed25519PrivateKey:
    """Generate an Ed25519 keypair and serve its public JWK via PyJWKClient."""
    private_key, _ = generate_ed25519_keypair()
    jwks = jwks_for(private_key, "key-1")
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda self: jwks)
    return private_key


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


def build_video_test_settings(**overrides: Any) -> VideoEngineSettings:
    """Build fast CPU mock settings for video unit & integration tests."""
    defaults: dict[str, Any] = {
        "async_startup": False,
        "instance_id": "inst-1",
        "user_id": "user-1",
        "jwt_jwks_url": "https://api.example.test/.well-known/engine-jwks.json",
        "startup_idle_timeout_s": 10.0,
        "disconnect_timeout_s": 5.0,
        "ws_auth_timeout_s": 1.0,
        "stats_interval_s": 0.2,
    }
    defaults.update(overrides)
    return VideoEngineSettings(**defaults)
