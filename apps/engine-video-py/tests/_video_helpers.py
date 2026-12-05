"""Synthetic image builders and settings helpers for engine-video-py tests."""

from __future__ import annotations

import io
from typing import Any

from metamorph_engine_video.config import VideoEngineSettings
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


def create_mock_video_app(
    settings: VideoEngineSettings | None = None,
    *,
    chunk_frames: int = 2,
    simulate_latency: bool = False,
    **kwargs: Any,
) -> Any:
    """Create a FastAPI video app wired to `SimulatedVideoPipeline` for CPU tests."""
    from metamorph_engine_video.main import create_app
    from metamorph_engine_video.pipelines.mock_video import SimulatedVideoPipeline

    return create_app(
        settings or build_video_test_settings(),
        pipeline_factory=lambda s: SimulatedVideoPipeline(
            s, chunk_frames=chunk_frames, simulate_latency=simulate_latency
        ),
        **kwargs,
    )
