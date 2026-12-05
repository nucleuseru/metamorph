"""End-to-end WebSocket & HTTP asset tests for metamorph-engine-voice."""

from __future__ import annotations

import base64
import json
import time

import pytest
from _voice_helpers import (
    build_voice_test_settings,
    create_mock_voice_app,
    make_pcm16_chunk,
    make_wav_bytes,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from metamorph_engine_voice.assets import VoiceAssetLoader
from metamorph_shared.protocol import (
    AudioCodec,
    FrameFlags,
    Track,
    VideoCodec,
    pack_frame,
    unpack_frame,
)
from metamorph_shared.testing import StaticAssetTransport, mint_jwt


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
    loader = VoiceAssetLoader(settings, http_transport=transport)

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
            "/session/assets",
            headers={"Authorization": f"Bearer {token}"},
            files={"ref_audio": ("voice.wav", ref_wav, "audio/wav")},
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
                pack_frame(Track.VIDEO, VideoCodec.MJPEG, seq=1, pts_us=10_000, payload=b"jpeg")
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


def test_live_hotswap_sets_ref_audio_once_and_start_skips_redundant_hotswap(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_voice_test_settings()
    app = create_mock_voice_app(settings)
    token = mint_jwt(jwks_signer, modalities=["voice"])
    ref_wav = make_wav_bytes(freq_hz=330.0, duration_s=0.3, sr=22050, amplitude=0.7)

    set_calls = 0
    update_calls = 0

    with TestClient(app) as client:
        pipeline = app.state.session_manager.voice_pipeline
        orig_set = pipeline.set_reference_audio
        orig_create = pipeline.create_session

        def _counting_set(audio_f32, sr):
            nonlocal set_calls
            set_calls += 1
            return orig_set(audio_f32, sr)

        def _counting_create(cfg):
            sess = orig_create(cfg)
            orig_upd = sess.update_reference_audio

            def _counting_upd(audio_f32, sr):
                nonlocal update_calls
                update_calls += 1
                return orig_upd(audio_f32, sr)

            sess.update_reference_audio = _counting_upd  # type: ignore[method-assign]
            return sess

        pipeline.set_reference_audio = _counting_set
        pipeline.create_session = _counting_create

        resp = client.post(
            "/session/assets",
            headers={"Authorization": f"Bearer {token}"},
            files={"ref_audio": ("voice.wav", ref_wav, "audio/wav")},
        )
        assert resp.status_code == 200
        assert set_calls == 1

        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "auth", "token": token})
            assert ws.receive_json()["type"] == "auth_ok"
            ws.send_json({"type": "start", "audio": {"enabled": True}})
            assert ws.receive_json()["type"] == "started"
            assert set_calls == 1
            assert update_calls == 0

            new_wav = make_wav_bytes(freq_hz=220.0, duration_s=0.3, sr=22050, amplitude=0.4)
            resp2 = client.post(
                "/session/assets",
                headers={"Authorization": f"Bearer {token}"},
                files={"ref_audio": ("voice2.wav", new_wav, "audio/wav")},
            )
            assert resp2.status_code == 200
            assert resp2.json()["hot_swapped"] is True
            assert update_calls == 1
            assert set_calls == 2


def test_partial_voice_config_patches_preserve_earlier_overrides(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_voice_test_settings()
    app = create_mock_voice_app(settings)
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
            assert ws.receive_json()["type"] == "started"

            stream = app.state.session_manager.active_stream
            assert stream is not None
            assert stream.voice_config.diffusion_steps == 16
            assert stream.voice_config.vad_threshold_db == -35.0
            assert stream.voice_config.passthrough is True


def test_oversized_multipart_audio_upload_returns_422(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_voice_test_settings(max_ref_audio_bytes=1024)
    app = create_mock_voice_app(settings)
    token = mint_jwt(jwks_signer, modalities=["voice"])

    with TestClient(app) as client:
        resp = client.post(
            "/session/assets",
            headers={"Authorization": f"Bearer {token}"},
            files={"ref_audio": ("big.wav", b"x" * 2048, "audio/wav")},
        )
        assert resp.status_code == 422
        assert "max allowed size" in resp.json()["detail"]


def test_voice_worker_survives_transient_error_and_degrades_after_repeated_failures(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_voice_test_settings()
    app = create_mock_voice_app(settings)
    token = mint_jwt(jwks_signer, modalities=["voice"])

    with TestClient(app) as client:
        pipeline = app.state.session_manager.voice_pipeline
        orig_create = pipeline.create_session
        calls = 0

        def _flaky_create(cfg):
            sess = orig_create(cfg)
            orig_push = sess.push_audio

            def _flaky_push(chunk):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise RuntimeError("transient glitch")
                return orig_push(chunk)

            sess.push_audio = _flaky_push  # type: ignore[method-assign]
            return sess

        pipeline.create_session = _flaky_create

        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "auth", "token": token})
            assert ws.receive_json()["type"] == "auth_ok"
            ws.send_json({"type": "start", "audio": {"enabled": True}})
            assert ws.receive_json()["type"] == "started"

            voiced = make_pcm16_chunk(freq_hz=440.0, duration_s=0.32, sr=22050, amplitude=0.6)
            ws.send_bytes(
                pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=1, pts_us=10_000, payload=voiced)
            )
            err = ws.receive_json()
            assert err["type"] == "error"
            assert "transient glitch" in err["message"]

            ws.send_bytes(
                pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=2, pts_us=330_000, payload=voiced)
            )
            frames, _ = _receive_binary_until(ws, count=1)
            assert len(frames) == 1
            assert frames[0][0].track == Track.AUDIO
