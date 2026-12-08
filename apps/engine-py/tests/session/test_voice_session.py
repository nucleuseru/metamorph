"""End-to-end WebSocket & HTTP asset tests for metamorph-engine (voice)."""

from __future__ import annotations

import base64
import json
import time

import pytest
from _testing import StaticAssetTransport, mint_jwt
from _voice_helpers import (
    build_voice_test_settings,
    create_mock_voice_app,
    make_pcm16_chunk,
    make_wav_bytes,
)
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
from metamorph_engine.session.assets import AssetLoader
from metamorph_engine.voice.base import AudioSessionConfig
from metamorph_engine.voice.mock import SimulatedVoicePipeline, SimulatedVoiceSession


def _receive_binary_until(ws, *, count: int, timeout_s: float = 2.0):
    frames = []
    texts = []
    deadline = time.monotonic() + timeout_s
    while len(frames) < count and time.monotonic() < deadline:
        msg = ws.receive()
        if msg.get("bytes") is not None:
            frames.append(unpack_frame(msg["bytes"]))
        elif msg.get("text") is not None:
            texts.append(json.loads(msg["text"]))
    return frames, texts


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


def test_voice_pod_streams_and_hot_swaps_reference_audio(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_voice_test_settings()
    app = create_mock_voice_app(settings)
    token = mint_jwt(jwks_signer, modalities=["voice"])
    ref_wav = make_wav_bytes(freq_hz=330.0, duration_s=0.3, sr=22050, amplitude=0.7)

    with TestClient(app) as client:
        upload_resp = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {token}"},
            json={"ref_audio_base64": base64.b64encode(ref_wav).decode("ascii")},
        )
        assert upload_resp.status_code == 200
        assert upload_resp.json()["assets"]["has_ref_audio"] is True
        assert upload_resp.json()["assets"]["video_ready"] is False

        # Video config patch is forbidden on voice-only engine
        bad_cfg = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {token}"},
            json={"prompt": "knight"},
        )
        assert bad_cfg.status_code == 403

        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "auth", "token": token})
            assert ws.receive_json()["type"] == "auth_ok"

            ws.send_json(
                {
                    "type": "start",
                    "audio": {
                        "enabled": True,
                        "input_codec": "pcm_s16le",
                        "output_codec": "pcm_s16le",
                        "input_sample_rate": 22050,
                        "output_sample_rate": 22050,
                    },
                }
            )
            started = ws.receive_json()
            assert started["type"] == "started"
            assert started["voice_active"] is True
            assert started["video_active"] is False

            # Send 320ms voiced PCM chunk
            voiced = make_pcm16_chunk(freq_hz=440.0, duration_s=0.32, sr=22050, amplitude=0.6)
            ws.send_bytes(
                pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=1, pts_us=200_000, payload=voiced)
            )
            frames, _ = _receive_binary_until(ws, count=1)
            assert len(frames) == 1
            hdr, payload = frames[0]
            assert hdr.track == Track.AUDIO
            assert hdr.flags & FrameFlags.SPEECH_ACTIVE
            assert len(payload) == len(voiced)

            # Send silent chunks past 0.5s hangover -> VAD marks SILENCE
            silent = b"\x00\x00" * 7056
            ws.send_bytes(
                pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=2, pts_us=900_000, payload=silent)
            )
            ws.send_bytes(
                pack_frame(
                    Track.AUDIO, AudioCodec.PCM_S16LE, seq=3, pts_us=1_220_000, payload=silent
                )
            )
            ws.send_bytes(
                pack_frame(
                    Track.AUDIO, AudioCodec.PCM_S16LE, seq=4, pts_us=1_540_000, payload=silent
                )
            )
            frames2, _ = _receive_binary_until(ws, count=3)
            assert frames2[-1][0].flags & FrameFlags.SILENCE

            # Reject video frame on voice engine
            ws.send_bytes(
                pack_frame(
                    Track.VIDEO,
                    VideoCodec.H264_ANNEXB,
                    seq=1,
                    pts_us=10_000,
                    payload=b"\x00\x00\x00\x01\x65",
                )
            )
            vid_err = ws.receive_json()
            assert vid_err["type"] == "error"

            # Odd-byte PCM payload emits protocol_error JSON without dropping WS session
            ws.send_bytes(
                pack_frame(
                    Track.AUDIO,
                    AudioCodec.PCM_S16LE,
                    seq=5,
                    pts_us=1_860_000,
                    payload=b"\x01\x02\x03",
                )
            )
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "protocol_error"

            # Hot-swap reference audio via HTTP while WS stream is active
            new_wav = make_wav_bytes(freq_hz=220.0, duration_s=0.3, sr=22050, amplitude=0.2)
            b64_wav = base64.b64encode(new_wav).decode("ascii")
            swap_resp = client.post(
                "/session/config",
                headers={"Authorization": f"Bearer {token}"},
                json={"ref_audio_base64": b64_wav, "audio": {"passthrough": False}},
            )
            assert swap_resp.status_code == 200
            assert swap_resp.json()["hot_swapped"] is True

            # Verify latency telemetry
            status_resp = client.get(
                "/session/status",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert status_resp.status_code == 200
            sync_data = status_resp.json()["sync"]
            assert set(sync_data.keys()) == {"video_latency_ms", "audio_latency_ms"}
            assert sync_data["video_latency_ms"] == 0.0
            assert sync_data["audio_latency_ms"] >= 0.0

            ws.send_json({"type": "stop"})
            stop_msg = None
            for _ in range(10):
                msg = ws.receive_json()
                if msg["type"] == "stopped":
                    stop_msg = msg
                    break
            assert stop_msg is not None


def test_partial_voice_config_patches_preserve_earlier_overrides(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    observed_configs: list[AudioSessionConfig] = []

    class _CapturingVoicePipeline(SimulatedVoicePipeline):
        def create_session(self, config):
            observed_configs.append(config)
            return super().create_session(config)

    settings = build_voice_test_settings()
    app = create_app(
        settings,
        voice_pipeline_factory=lambda s: _CapturingVoicePipeline(s, simulate_latency=False),
    )
    token = mint_jwt(jwks_signer, modalities=["voice"])

    with TestClient(app) as client:
        assert (
            client.post(
                "/session/config",
                headers={"Authorization": f"Bearer {token}"},
                json={"audio": {"diffusion_steps": 16, "vad_threshold_db": -35.0}},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/session/config",
                headers={"Authorization": f"Bearer {token}"},
                json={"audio": {"passthrough": True}},
            ).status_code
            == 200
        )

        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "auth", "token": token})
            assert ws.receive_json()["type"] == "auth_ok"
            ws.send_json({"type": "start", "audio": {"enabled": True}})
            started = ws.receive_json()
            assert started["type"] == "started"
            assert started["voice_active"] is True

            # Verify passthrough=True from the 2nd patch takes effect cleanly on audio output
            voiced = make_pcm16_chunk(freq_hz=440.0, duration_s=0.32, sr=22050, amplitude=0.6)
            ws.send_bytes(
                pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=1, pts_us=100_000, payload=voiced)
            )
            frames, _ = _receive_binary_until(ws, count=1)
            assert len(frames) == 1
            assert frames[0][0].flags & FrameFlags.PASSTHROUGH

    assert len(observed_configs) == 1
    assert observed_configs[0].diffusion_steps == 16
    assert observed_configs[0].vad_threshold_db == -35.0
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

    settings = build_voice_test_settings()
    app = create_app(
        settings,
        voice_pipeline_factory=lambda s: _FlakyVoicePipeline(s, simulate_latency=False),
    )
    token = mint_jwt(jwks_signer, modalities=["voice"])

    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "auth_ok"
        ws.send_json({"type": "start", "audio": {"enabled": True}})
        assert ws.receive_json()["type"] == "started"

        voiced = make_pcm16_chunk(freq_hz=440.0, duration_s=0.32, sr=22050, amplitude=0.6)

        # Chunk 1 fails transiently -> error JSON emitted, session stays alive
        ws.send_bytes(
            pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=1, pts_us=10_000, payload=voiced)
        )
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "glitch-1" in err["message"]

        # Chunk 2 succeeds -> resets consecutive failure counter and emits audio frame
        ws.send_bytes(
            pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=2, pts_us=330_000, payload=voiced)
        )
        frames, _ = _receive_binary_until(ws, count=1)
        assert len(frames) == 1
        assert frames[0][0].track == Track.AUDIO

        # Chunks 3..7 (5 consecutive failures) trigger voice circuit-breaker degradation
        for seq in range(3, 8):
            ws.send_bytes(
                pack_frame(
                    Track.AUDIO,
                    AudioCodec.PCM_S16LE,
                    seq=seq,
                    pts_us=seq * 320_000,
                    payload=voiced,
                )
            )
            e = ws.receive_json()
            assert e["type"] == "error"

        # Subsequent audio frame is rejected because voice modality has been disabled
        ws.send_bytes(
            pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=8, pts_us=8 * 320_000, payload=voiced)
        )
        disabled_err = ws.receive_json()
        assert disabled_err["type"] == "error"
        assert "not active" in disabled_err["message"]
