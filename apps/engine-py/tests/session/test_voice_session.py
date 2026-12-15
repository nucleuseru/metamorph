"""End-to-end WebRTC & HTTP asset tests for metamorph-engine (voice)."""

from __future__ import annotations

import base64
import time

import numpy as np
import pytest
from _testing import SAMPLE_OFFER_SDP, FakeWebRtcHub, StaticAssetTransport, mint_jwt
from _voice_helpers import (
    build_voice_test_settings,
    create_mock_voice_app,
    make_f32_chunk,
    make_wav_bytes,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from metamorph_engine.main import create_app
from metamorph_engine.session.assets import AssetLoader
from metamorph_engine.voice.base import AudioChunkIn, AudioSessionConfig
from metamorph_engine.voice.mock import SimulatedVoicePipeline, SimulatedVoiceSession


@pytest.mark.asyncio
async def test_voice_asset_loader_decodes_and_resamples() -> None:
    wav_48k_stereo = make_wav_bytes(freq_hz=440.0, duration_s=0.2, sr=48000, channels=2)
    transport = StaticAssetTransport({"https://assets.example.com/ref.wav": wav_48k_stereo})
    settings = build_voice_test_settings(allowed_asset_hosts="assets.example.com")
    loader = AssetLoader(settings, http_transport=transport)

    audio = await loader.load_ref_audio(
        target_sr=22050,
        url="https://assets.example.com/ref.wav",
    )
    assert audio.dtype.name == "float32"
    assert 4380 <= audio.shape[0] <= 4440


def test_voice_pod_streams_and_emits_speech_active_over_datachannel(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_voice_test_settings(av_sync_enabled=False)
    app = create_mock_voice_app(settings)
    token = mint_jwt(jwks_signer, modalities=["voice"])
    headers = {"Authorization": f"Bearer {token}"}
    ref_wav = make_wav_bytes(freq_hz=330.0, duration_s=0.3, sr=22050, amplitude=0.7)

    with TestClient(app) as client:
        upload_resp = client.post(
            "/session/config",
            headers=headers,
            json={"ref_audio_base64": base64.b64encode(ref_wav).decode("ascii")},
        )
        assert upload_resp.status_code == 200
        assert upload_resp.json()["assets"]["has_ref_audio"] is True
        assert upload_resp.json()["assets"]["video_ready"] is False

        # Video config patch is forbidden on voice-only engine
        bad_cfg = client.post("/session/config", headers=headers, json={"prompt": "knight"})
        assert bad_cfg.status_code == 403

        offer = client.post(
            "/webrtc/offer",
            headers=headers,
            json={"sdp": SAMPLE_OFFER_SDP, "config": {"audio": {"enabled": True}}},
        )
        assert offer.status_code == 201
        ans = offer.json()
        assert ans["voice_active"] is True
        assert ans["video_active"] is False
        assert ans["audio_config"]["sample_rate"] == 48000

        peer = app.state.test_webrtc_hub.latest

        # Inject voiced PCM chunk -> speech_active=True emitted on DataChannel + audio pushed
        voiced = make_f32_chunk(freq_hz=440.0, duration_s=0.06, sr=22050, amplitude=0.6)
        peer.inject_audio(AudioChunkIn(samples=voiced, sample_rate=22050, seq=1, pts_us=200_000))

        deadline = time.monotonic() + 2.0
        while (
            not any(m == {"type": "speech_active", "active": True} for m in peer.control_out)
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        assert any(m == {"type": "speech_active", "active": True} for m in peer.control_out)
        assert len(peer.audio_out) >= 1

        # Inject silent PCM chunk -> speech_active=False transition
        silent = np.zeros(int(22050 * 0.06), dtype=np.float32)
        peer.inject_audio(AudioChunkIn(samples=silent, sample_rate=22050, seq=2, pts_us=300_000))
        deadline = time.monotonic() + 2.0
        while (
            not any(m == {"type": "speech_active", "active": False} for m in peer.control_out)
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        assert any(m == {"type": "speech_active", "active": False} for m in peer.control_out)

        # Hot-swap reference audio via HTTP while WebRTC stream is active
        new_wav = make_wav_bytes(freq_hz=220.0, duration_s=0.3, sr=22050, amplitude=0.2)
        swap_resp = client.post(
            "/session/config",
            headers=headers,
            json={
                "ref_audio_base64": base64.b64encode(new_wav).decode("ascii"),
                "audio": {"passthrough": False},
            },
        )
        assert swap_resp.status_code == 200
        assert swap_resp.json()["hot_swapped"] is True

        status_resp = client.get("/session/status", headers=headers)
        assert status_resp.status_code == 200
        sync_data = status_resp.json()["sync"]
        assert sync_data["video_latency_ms"] == 0.0
        assert sync_data["audio_latency_ms"] >= 0.0

        peer.inject_control({"type": "stop"})
        assert any(m.get("type") == "stopped" for m in peer.control_out)


def test_partial_voice_config_patches_preserve_earlier_overrides(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    observed_configs: list[AudioSessionConfig] = []

    class _CapturingVoicePipeline(SimulatedVoicePipeline):
        def create_session(self, config):
            observed_configs.append(config)
            return super().create_session(config)

    settings = build_voice_test_settings()
    hub = FakeWebRtcHub()
    app = create_app(
        settings,
        voice_pipeline_factory=lambda s: _CapturingVoicePipeline(s, simulate_latency=False),
        webrtc_transport_factory=hub,
    )
    token = mint_jwt(jwks_signer, modalities=["voice"])
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        assert (
            client.post(
                "/session/config",
                headers=headers,
                json={"audio": {"diffusion_steps": 16, "vad_threshold": 0.6}},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/session/config",
                headers=headers,
                json={"audio": {"passthrough": True}},
            ).status_code
            == 200
        )

        ans = client.post(
            "/webrtc/offer",
            headers=headers,
            json={"sdp": SAMPLE_OFFER_SDP, "config": {"audio": {"enabled": True}}},
        )
        assert ans.status_code == 201
        assert ans.json()["voice_active"] is True

    assert len(observed_configs) == 1
    assert observed_configs[0].diffusion_steps == 16
    assert observed_configs[0].vad_threshold == 0.6
    assert observed_configs[0].passthrough is True


def test_oversized_base64_audio_upload_returns_422(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_voice_test_settings(max_ref_audio_bytes=1024)
    app = create_mock_voice_app(settings)
    token = mint_jwt(jwks_signer, modalities=["voice"])

    with TestClient(app) as client:
        resp = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {token}"},
            json={"ref_audio_base64": base64.b64encode(b"x" * 2048).decode("ascii")},
        )
        assert resp.status_code == 422
        assert "exceeds max allowed size" in resp.json()["detail"]


def test_voice_worker_survives_transient_error_and_degrades_after_repeated_failures(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    calls = 0
    fail_sequence = {1, 3, 4, 5, 6, 7}

    class _FlakyVoiceSession(SimulatedVoiceSession):
        def push_audio(self, chunk):
            nonlocal calls
            calls += 1
            if calls in fail_sequence:
                raise RuntimeError(f"glitch-{calls}")
            return super().push_audio(chunk)

    class _FlakyVoicePipeline(SimulatedVoicePipeline):
        def create_session(self, config):
            return _FlakyVoiceSession(self, config)

    settings = build_voice_test_settings(av_sync_enabled=False)
    hub = FakeWebRtcHub()
    app = create_app(
        settings,
        voice_pipeline_factory=lambda s: _FlakyVoicePipeline(s, simulate_latency=False),
        webrtc_transport_factory=hub,
    )
    token = mint_jwt(jwks_signer, modalities=["voice"])
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        assert (
            client.post(
                "/webrtc/offer",
                headers=headers,
                json={"sdp": SAMPLE_OFFER_SDP, "config": {"audio": {"enabled": True}}},
            ).status_code
            == 201
        )
        peer = hub.latest
        voiced = make_f32_chunk(freq_hz=440.0, duration_s=0.04, sr=22050, amplitude=0.6)

        for seq in range(1, 8):
            peer.inject_audio(
                AudioChunkIn(samples=voiced, sample_rate=22050, seq=seq, pts_us=seq * 40_000)
            )

        deadline = time.monotonic() + 2.0
        while (
            sum(1 for m in peer.control_out if m.get("type") == "error") < 6
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)

        errors = [m for m in peer.control_out if m.get("type") == "error"]
        assert len(errors) >= 6
        assert any("glitch-1" in m["message"] for m in errors)
        # Chunk 2 succeeded before circuit-breaker tripped
        assert len(peer.audio_out) >= 1
        assert app.state.session_manager.active_stream.voice_active is False
