"""End-to-end dual-modality WebRTC signaling, media, and HTTP hot-swap tests."""

from __future__ import annotations

import base64
import time

from _testing import SAMPLE_OFFER_SDP, FakeWebRtcHub, make_i420_frame, mint_jwt
from _video_helpers import make_jpeg_bytes
from _voice_helpers import make_f32_chunk, make_wav_bytes
from conftest import build_engine_test_settings
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from metamorph_engine.main import create_app
from metamorph_engine.video.base import VideoFrameIn
from metamorph_engine.video.mock import SimulatedVideoPipeline
from metamorph_engine.voice.base import AudioChunkIn
from metamorph_engine.voice.mock import SimulatedVoicePipeline


def _create_dual_app(**setting_overrides: object):
    setting_overrides.setdefault("stats_interval_s", 10.0)
    setting_overrides.setdefault("av_sync_enabled", False)
    settings = build_engine_test_settings(
        enable_voice=True,
        enable_video=True,
        **setting_overrides,
    )
    hub = FakeWebRtcHub()
    app = create_app(
        settings,
        voice_pipeline_factory=lambda s: SimulatedVoicePipeline(s, simulate_latency=False),
        video_pipeline_factory=lambda s: SimulatedVideoPipeline(
            s, chunk_frames=2, simulate_latency=False
        ),
        webrtc_transport_factory=hub,
    )
    app.state.test_webrtc_hub = hub
    return app


def test_dual_modality_health_ready_status(jwks_signer: Ed25519PrivateKey) -> None:
    app = _create_dual_app()
    token = mint_jwt(jwks_signer, modalities=["voice", "video"])

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["enabled_modalities"] == ["voice", "video"]

        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["enabled_modalities"] == ["voice", "video"]

        status = client.get("/session/status", headers={"Authorization": f"Bearer {token}"})
        assert status.status_code == 200
        body = status.json()
        assert body["enabled_modalities"] == ["voice", "video"]
        assert body["assets"]["voice_ready"] is True
        assert body["assets"]["video_ready"] is True


def test_dual_modality_webrtc_streaming_and_hotswap(jwks_signer: Ed25519PrivateKey) -> None:
    app = _create_dual_app()
    token = mint_jwt(jwks_signer, modalities=["voice", "video"])
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        offer_resp = client.post(
            "/webrtc/offer",
            headers=headers,
            json={
                "sdp": SAMPLE_OFFER_SDP,
                "config": {
                    "prompt": "cyberpunk armor",
                    "video": {"enabled": True, "width": 64, "height": 48, "fps": 24},
                    "audio": {"enabled": True},
                },
            },
        )
        assert offer_resp.status_code == 201
        ans = offer_resp.json()
        assert ans["voice_active"] is True
        assert ans["video_active"] is True
        assert ans["video_config"]["width"] == 64
        assert ans["video_config"]["height"] == 48
        assert ans["audio_config"]["sample_rate"] == 48000

        peer = app.state.test_webrtc_hub.latest

        for seq in (1, 2, 3):
            peer.inject_video(
                VideoFrameIn(
                    i420=make_i420_frame(64, 48, fill=80 + seq),
                    width=64,
                    height=48,
                    seq=seq,
                    pts_us=seq * 41_667,
                )
            )
        peer.inject_audio(
            AudioChunkIn(
                samples=make_f32_chunk(duration_s=0.06, sr=22050),
                sample_rate=22050,
                seq=1,
                pts_us=40_000,
            )
        )

        deadline = time.monotonic() + 2.0
        while (len(peer.video_out) < 2 or len(peer.audio_out) < 1) and time.monotonic() < deadline:
            time.sleep(0.02)

        assert len(peer.video_out) >= 2
        assert len(peer.audio_out) >= 1

        # Hot-swap ref_image + prompt + ref_audio via HTTP /session/config while streaming
        resp = client.post(
            "/session/config",
            headers=headers,
            json={
                "prompt": "astronaut suit",
                "ref_image_base64": base64.b64encode(make_jpeg_bytes()).decode("ascii"),
                "ref_audio_base64": base64.b64encode(make_wav_bytes()).decode("ascii"),
            },
        )
        assert resp.status_code == 200
        upd = resp.json()
        assert upd["hot_swapped"] is True
        assert upd["assets"]["has_prompt"] is True
        assert upd["assets"]["has_ref_image"] is True
        assert upd["assets"]["has_ref_audio"] is True

        peer.inject_control({"type": "stop"})
        assert any(m.get("type") == "stopped" for m in peer.control_out)
        assert peer.closed is True


def test_dual_engine_rejects_unauthorized_modality_in_token(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    app = _create_dual_app()
    voice_only_token = mint_jwt(jwks_signer, modalities=["voice"])
    headers = {"Authorization": f"Bearer {voice_only_token}"}

    with TestClient(app) as client:
        resp = client.post(
            "/webrtc/offer",
            headers=headers,
            json={"sdp": SAMPLE_OFFER_SDP, "config": {"prompt": "forbidden video prompt"}},
        )
        assert resp.status_code == 403

        ok = client.post(
            "/webrtc/offer",
            headers=headers,
            json={"sdp": SAMPLE_OFFER_SDP, "config": {"audio": {"enabled": True}}},
        )
        assert ok.status_code == 201
        body = ok.json()
        assert body["voice_active"] is True
        assert body["video_active"] is False
