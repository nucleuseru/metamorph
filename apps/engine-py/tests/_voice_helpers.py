"""Synthetic audio builders and settings helpers for engine voice tests."""

from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np
from metamorph_engine.config import EngineSettings


def make_wav_bytes(
    *,
    freq_hz: float = 440.0,
    duration_s: float = 0.25,
    sr: int = 22050,
    amplitude: float = 0.5,
    channels: int = 1,
) -> bytes:
    """Create a valid PCM16 WAV file in memory."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    mono = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    interleaved = np.repeat(mono[:, None], channels, axis=1).reshape(-1) if channels > 1 else mono
    pcm16 = (np.clip(interleaved, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def make_f32_chunk(
    *,
    freq_hz: float = 440.0,
    duration_s: float = 0.25,
    sr: int = 22050,
    amplitude: float = 0.5,
) -> np.ndarray:
    """Create mono float32 PCM samples in [-1, 1]."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    return np.clip(amplitude * np.sin(2.0 * np.pi * freq_hz * t), -1.0, 1.0).astype(np.float32)


def build_voice_test_settings(**overrides: Any) -> EngineSettings:
    """Build fast CPU mock settings for voice unit & integration tests."""
    defaults: dict[str, Any] = {
        "async_startup": False,
        "enable_voice": True,
        "enable_video": False,
        "instance_id": "inst-1",
        "user_id": "user-1",
        "jwt_jwks_url": "https://api.example.test/.well-known/engine-jwks.json",
        "startup_idle_timeout_s": 10.0,
        "disconnect_timeout_s": 5.0,
        "stats_interval_s": 0.2,
    }
    defaults.update(overrides)
    return EngineSettings(**defaults)


def create_mock_voice_app(
    settings: EngineSettings | None = None,
    *,
    simulate_latency: bool = False,
    **kwargs: Any,
) -> Any:
    """Create a FastAPI voice app wired to `SimulatedVoicePipeline` for CPU tests."""
    from _testing import FakeWebRtcHub
    from metamorph_engine.main import create_app
    from metamorph_engine.voice.mock import SimulatedVoicePipeline

    hub = kwargs.pop("webrtc_transport_factory", None) or FakeWebRtcHub()
    app = create_app(
        settings or build_voice_test_settings(),
        voice_pipeline_factory=lambda s: SimulatedVoicePipeline(
            s, simulate_latency=simulate_latency
        ),
        webrtc_transport_factory=hub,
        **kwargs,
    )
    app.state.test_webrtc_hub = hub
    return app
