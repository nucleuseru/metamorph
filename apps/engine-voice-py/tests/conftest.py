"""Shared pytest fixtures and synthetic audio builders for engine-voice-py."""

from __future__ import annotations

import io
import wave
from typing import Any

import jwt
import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from metamorph_engine_voice.config import VoiceEngineSettings
from metamorph_shared.testing import generate_ed25519_keypair, jwks_for


@pytest.fixture
def jwks_signer(monkeypatch: pytest.MonkeyPatch) -> Ed25519PrivateKey:
    """Generate an Ed25519 keypair and serve its public JWK via PyJWKClient."""
    private_key, _ = generate_ed25519_keypair()
    jwks = jwks_for(private_key, "key-1")
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda self: jwks)
    return private_key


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


def make_pcm16_chunk(
    *,
    freq_hz: float = 440.0,
    duration_s: float = 0.25,
    sr: int = 22050,
    amplitude: float = 0.5,
) -> bytes:
    """Create raw PCM16 LE mono samples."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave_f32 = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    return (np.clip(wave_f32, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def build_voice_test_settings(**overrides: Any) -> VoiceEngineSettings:
    """Build fast CPU mock settings for voice unit & integration tests."""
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
    return VoiceEngineSettings(**defaults)
