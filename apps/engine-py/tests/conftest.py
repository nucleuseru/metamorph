"""Shared pytest fixtures and synthetic asset builders for engine-py tests."""

from __future__ import annotations

from typing import Any

import jwt
import pytest
from _testing import generate_ed25519_keypair, jwks_for, make_jpeg_bytes  # noqa: F401
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from metamorph_engine.config import EngineSettings


@pytest.fixture
def jwks_signer(monkeypatch: pytest.MonkeyPatch) -> Ed25519PrivateKey:
    """Generate an Ed25519 keypair and serve its public JWK via PyJWKClient."""
    private_key, _ = generate_ed25519_keypair()
    jwks = jwks_for(private_key, "key-1")
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda self: jwks)
    return private_key


def build_engine_test_settings(**overrides: Any) -> EngineSettings:
    """Build fast CPU mock settings for unified engine unit & integration tests."""
    defaults: dict[str, Any] = {
        "async_startup": False,
        "instance_id": "inst-1",
        "user_id": "user-1",
        "jwt_jwks_url": "https://api.example.test/.well-known/engine-jwks.json",
        "startup_idle_timeout_s": 10.0,
        "disconnect_timeout_s": 5.0,
        "stats_interval_s": 0.2,
    }
    defaults.update(overrides)
    return EngineSettings(**defaults)


def create_mock_engine_app(
    settings: EngineSettings | None = None,
    **kwargs: Any,
) -> Any:
    """Create a FastAPI app wired to simulated CPU pipelines for tests."""
    from _testing import FakeWebRtcHub
    from metamorph_engine.main import create_app
    from metamorph_engine.video.mock import SimulatedVideoPipeline
    from metamorph_engine.voice.mock import SimulatedVoicePipeline

    cfg = settings or build_engine_test_settings(enable_voice=True, enable_video=False)
    hub = kwargs.pop("webrtc_transport_factory", None) or FakeWebRtcHub()
    app = create_app(
        cfg,
        voice_pipeline_factory=lambda s: SimulatedVoicePipeline(s, simulate_latency=False),
        video_pipeline_factory=lambda s: SimulatedVideoPipeline(
            s, chunk_frames=2, simulate_latency=False
        ),
        webrtc_transport_factory=hub,
        **kwargs,
    )
    app.state.test_webrtc_hub = hub
    return app
