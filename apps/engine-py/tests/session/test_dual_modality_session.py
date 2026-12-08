"""End-to-end dual-modality multiplexed WebSocket & HTTP tests for metamorph-engine."""

from __future__ import annotations

import base64
import threading

from _testing import mint_jwt
from _video_helpers import make_jpeg_bytes
from _voice_helpers import make_pcm16_chunk, make_wav_bytes
from conftest import build_engine_test_settings
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from metamorph_engine.main import create_app
from metamorph_engine.server.protocol import (
    AudioCodec,
    FrameFlags,
    Track,
    VideoCodec,
    pack_frame,
    unpack_frame,
)
from metamorph_engine.video.mock import SimulatedVideoPipeline
from metamorph_engine.voice.mock import SimulatedVoicePipeline


def _create_dual_app(**setting_overrides: object):
    setting_overrides.setdefault("stats_interval_s", 10.0)
    settings = build_engine_test_settings(
        enable_voice=True,
        enable_video=True,
        **setting_overrides,
    )
    return create_app(
        settings,
        voice_pipeline_factory=lambda s: SimulatedVoicePipeline(s, simulate_latency=False),
        video_pipeline_factory=lambda s: SimulatedVideoPipeline(
            s, chunk_frames=2, simulate_latency=False
        ),
    )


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


def test_dual_modality_multiplexed_ws_and_hotswap(jwks_signer: Ed25519PrivateKey) -> None:
    app = _create_dual_app()
    token = mint_jwt(jwks_signer, modalities=["voice", "video"])

    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "auth", "token": token})
        auth_ok = ws.receive_json()
        assert auth_ok["type"] == "auth_ok"
        assert auth_ok["enabled_modalities"] == ["voice", "video"]
        assert auth_ok["authorized_modalities"] == ["voice", "video"]

        ws.send_json(
            {
                "type": "start",
                "prompt": "cyberpunk armor",
                "video": {"enabled": True, "width": 64, "height": 64, "fps": 24},
                "audio": {"enabled": True, "input_codec": "pcm_s16le", "output_codec": "pcm_s16le"},
            }
        )
        started = ws.receive_json()
        assert started["type"] == "started"
        assert started["voice_active"] is True
        assert started["video_active"] is True

        # Send 3 video frames (ensures chunk of 2 flushes) and 1 audio chunk
        h264_idr = b"\x00\x00\x00\x01\x65idr"
        for seq in (1, 2, 3):
            ws.send_bytes(
                pack_frame(
                    track=Track.VIDEO,
                    codec=int(VideoCodec.H264_ANNEXB),
                    seq=seq,
                    pts_us=seq * 41_667,
                    payload=h264_idr,
                    flags=FrameFlags.KEYFRAME,
                )
            )
        ws.send_bytes(
            pack_frame(
                track=Track.AUDIO,
                codec=int(AudioCodec.PCM_S16LE),
                seq=1,
                pts_us=40_000,
                payload=make_pcm16_chunk(duration_s=0.32),
            )
        )

        seen_video = 0
        seen_audio = 0
        for _ in range(40):
            msg = ws.receive()
            raw = msg.get("bytes")
            if raw is None:
                continue
            hdr, _payload = unpack_frame(raw)
            if hdr.track == Track.VIDEO:
                seen_video += 1
            elif hdr.track == Track.AUDIO:
                seen_audio += 1
            if seen_video >= 2 and seen_audio >= 1:
                break

        assert seen_video >= 2
        assert seen_audio >= 1

        # Hot-swap both ref_image + prompt + ref_audio via HTTP /session/config while streaming
        resp = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {token}"},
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

        ws.send_json({"type": "stop"})
        for _ in range(20):
            msg = ws.receive()
            if msg.get("text") and '"stopped"' in msg["text"]:
                break
        else:
            raise AssertionError("Did not receive stopped ack")


def test_dual_engine_rejects_unauthorized_modality_in_token(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    app = _create_dual_app()
    voice_only_token = mint_jwt(jwks_signer, modalities=["voice"])

    with TestClient(app) as client:
        resp = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {voice_only_token}"},
            json={"prompt": "should be forbidden"},
        )
        assert resp.status_code == 403


def test_dual_modality_startup_overlaps_prepare_and_voice_before_video_warmup() -> None:
    events: list[str] = []
    barrier = threading.Barrier(2, timeout=2.0)

    class _RecordingVoicePipeline(SimulatedVoicePipeline):
        def warmup(self) -> None:
            events.append("voice.warmup:start")
            barrier.wait()
            super().warmup()
            events.append("voice.warmup:done")

    class _RecordingVideoPipeline(SimulatedVideoPipeline):
        def prepare(self) -> None:
            events.append("video.prepare:start")
            barrier.wait()
            events.append("video.prepare:done")

        def warmup(self) -> None:
            assert "voice.warmup:done" in events
            assert "video.prepare:done" in events
            events.append("video.warmup:start")
            super().warmup()
            events.append("video.warmup:done")

    settings = build_engine_test_settings(enable_voice=True, enable_video=True)
    app = create_app(
        settings,
        voice_pipeline_factory=lambda s: _RecordingVoicePipeline(s, simulate_latency=False),
        video_pipeline_factory=lambda s: _RecordingVideoPipeline(s, simulate_latency=False),
    )

    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200

    assert "voice.warmup:done" in events
    assert "video.prepare:done" in events
    assert events.index("video.warmup:start") > events.index("voice.warmup:done")
    assert events.index("video.warmup:start") > events.index("video.prepare:done")


def test_ws_protocol_control_error_paths_and_sync_stats(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    app = _create_dual_app(stats_interval_s=0.2)
    token = mint_jwt(jwks_signer, modalities=["voice", "video"])

    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "auth_ok"

        # Binary frame before start -> not_started
        ws.send_bytes(
            pack_frame(
                track=Track.AUDIO,
                codec=int(AudioCodec.PCM_S16LE),
                seq=1,
                pts_us=1000,
                payload=b"\x00\x00",
            )
        )
        not_started = ws.receive_json()
        assert not_started["type"] == "error"
        assert not_started["code"] == "not_started"

        # Invalid JSON & unknown message type
        ws.send_text("{bad-json")
        bad_json = ws.receive_json()
        assert bad_json["code"] == "bad_json"

        ws.send_json({"type": "totally_unknown"})
        unknown = ws.receive_json()
        assert unknown["code"] == "unknown_message"

        # Start with both modalities disabled -> invalid_config
        ws.send_json(
            {
                "type": "start",
                "video": {"enabled": False},
                "audio": {"enabled": False},
            }
        )
        invalid_cfg = ws.receive_json()
        assert invalid_cfg["code"] == "invalid_config"

        # Valid start -> receives periodic sync_stats
        ws.send_json({"type": "start", "video": {"enabled": True}, "audio": {"enabled": True}})
        assert ws.receive_json()["type"] == "started"

        stats = None
        for _ in range(15):
            msg = ws.receive_json()
            if msg["type"] == "sync_stats":
                stats = msg
                break
        assert stats is not None
        assert set(stats.keys()) >= {
            "type",
            "frames_in_video",
            "frames_in_audio",
            "frames_out_video",
            "frames_out_audio",
            "video_latency_ms",
            "audio_latency_ms",
        }
