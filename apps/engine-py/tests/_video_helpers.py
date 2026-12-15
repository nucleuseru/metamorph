"""Synthetic image builders and settings helpers for engine video tests."""

from __future__ import annotations

from typing import Any

from _testing import make_jpeg_bytes  # noqa: F401
from metamorph_engine.config import EngineSettings


def build_video_test_settings(**overrides: Any) -> EngineSettings:
    """Build fast CPU mock settings for video unit & integration tests."""
    defaults: dict[str, Any] = {
        "async_startup": False,
        "enable_voice": False,
        "enable_video": True,
        "instance_id": "inst-1",
        "user_id": "user-1",
        "jwt_jwks_url": "https://api.example.test/.well-known/engine-jwks.json",
        "startup_idle_timeout_s": 10.0,
        "disconnect_timeout_s": 5.0,
        "stats_interval_s": 0.2,
    }
    defaults.update(overrides)
    return EngineSettings(**defaults)


def create_mock_video_app(
    settings: EngineSettings | None = None,
    *,
    chunk_frames: int = 2,
    simulate_latency: bool = False,
    **kwargs: Any,
) -> Any:
    """Create a FastAPI video app wired to `SimulatedVideoPipeline` for CPU tests."""
    from _testing import FakeWebRtcHub
    from metamorph_engine.main import create_app
    from metamorph_engine.video.mock import SimulatedVideoPipeline

    hub = kwargs.pop("webrtc_transport_factory", None) or FakeWebRtcHub()
    app = create_app(
        settings or build_video_test_settings(),
        video_pipeline_factory=lambda s: SimulatedVideoPipeline(
            s, chunk_frames=chunk_frames, simulate_latency=simulate_latency
        ),
        webrtc_transport_factory=hub,
        **kwargs,
    )
    app.state.test_webrtc_hub = hub
    return app
