"""End-to-end WebSocket & HTTP asset tests for metamorph-engine (video)."""

from __future__ import annotations

import base64
import json
import threading
import time

import pytest
from _testing import StaticAssetTransport, mint_jwt
from _video_helpers import build_video_test_settings, create_mock_video_app, make_jpeg_bytes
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
from metamorph_engine.session.assets import AssetError, AssetLoader
from metamorph_engine.video.base import VideoFrameIn, VideoSessionConfig
from metamorph_engine.video.mock import SimulatedVideoPipeline, SimulatedVideoSession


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
async def test_video_asset_loader_decodes_url_and_base64() -> None:
    jpeg = make_jpeg_bytes(width=80, height=60, color=(200, 100, 50))
    transport = StaticAssetTransport({"https://assets.example.com/ref.jpg": jpeg})
    settings = build_video_test_settings(allowed_asset_hosts="assets.example.com")
    loader = AssetLoader(settings, http_transport=transport)

    img = await loader.load_ref_image(url="https://assets.example.com/ref.jpg")
    assert img.mode == "RGB"
    assert img.size == (80, 60)

    b64_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    img_b64 = await loader.load_ref_image(b64=b64_uri)
    assert img_b64.size == (80, 60)

    with pytest.raises(AssetError, match="Invalid reference image"):
        await loader.load_ref_image(raw_bytes=b"not-an-image")


def test_video_pod_rv2v_and_hot_swap(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    ref_img = make_jpeg_bytes(width=64, height=48, color=(220, 40, 40))
    transport = StaticAssetTransport({"https://cdn.example.com/avatar.jpg": ref_img})
    settings = build_video_test_settings(
        initial_prompt="turn into a cyberpunk robot",
        initial_ref_image_url="https://cdn.example.com/avatar.jpg",
        allowed_asset_hosts="cdn.example.com",
    )
    app = create_mock_video_app(settings, chunk_frames=2, asset_transport=transport)
    token = mint_jwt(jwks_signer, modalities=["video"])

    with TestClient(app) as client:
        status = client.get("/session/status", headers={"Authorization": f"Bearer {token}"}).json()
        assert status["assets"]["has_prompt"] is True
        assert status["assets"]["has_ref_image"] is True
        assert status["assets"]["video_ready"] is True
        assert status["assets"]["voice_ready"] is False

        # Voice config patch is forbidden on video-only engine
        bad_cfg = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {token}"},
            json={"audio": {"passthrough": True}},
        )
        assert bad_cfg.status_code == 403

        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "auth", "token": token})
            assert ws.receive_json()["type"] == "auth_ok"

            ws.send_json(
                {
                    "type": "start",
                    "video": {
                        "enabled": True,
                        "input_codec": "h264",
                        "output_codec": "h264",
                        "width": 840,
                        "height": 480,
                        "fps": 24,
                    },
                }
            )
            started = ws.receive_json()
            assert started["type"] == "started"
            assert started["video_active"] is True
            assert started["voice_active"] is False

            # Send 4 frames -> chunk 0 (2 frames) + chunk 1 (2 frames)
            cam_frame = b"\x00\x00\x00\x01\x65idr"
            for i in range(4):
                ws.send_bytes(
                    pack_frame(
                        Track.VIDEO,
                        VideoCodec.H264_ANNEXB,
                        seq=i + 1,
                        pts_us=100_000 + i * 41_667,
                        payload=cam_frame,
                    )
                )

            frames, _ = _receive_binary_until(ws, count=4)
            assert len(frames) == 4
            assert frames[0][0].flags & FrameFlags.KEYFRAME
            assert frames[1][0].flags & FrameFlags.END_OF_CHUNK
            assert frames[3][0].flags & FrameFlags.END_OF_CHUNK

            # Reject audio frame on video engine
            ws.send_bytes(
                pack_frame(
                    Track.AUDIO, AudioCodec.PCM_S16LE, seq=1, pts_us=10_000, payload=b"\x00\x00"
                )
            )
            aud_err = ws.receive_json()
            assert aud_err["type"] == "error"

            # Hot-swap to V2V by clearing ref_image and updating prompt via WS
            ws.send_json(
                {
                    "type": "update_config",
                    "prompt": "oil painting style",
                    "clear_ref_image": True,
                }
            )
            upd = None
            for _ in range(10):
                msg = ws.receive_json()
                if msg["type"] == "config_updated":
                    upd = msg
                    break
            assert upd is not None
            assert upd["hot_swapped"] is True
            assert upd["assets"]["has_ref_image"] is False
            assert upd["assets"]["prompt_preview"] == "oil painting style"

            # Verify latency telemetry
            status_resp = client.get(
                "/session/status",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert status_resp.status_code == 200
            sync_data = status_resp.json()["sync"]
            assert set(sync_data.keys()) == {"video_latency_ms", "audio_latency_ms"}
            assert sync_data["audio_latency_ms"] == 0.0
            assert sync_data["video_latency_ms"] >= 0.0


def test_partial_video_config_patches_preserve_earlier_overrides(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    observed_configs: list[VideoSessionConfig] = []

    class _CapturingVideoPipeline(SimulatedVideoPipeline):
        def create_session(self, config, ref_image=None):
            observed_configs.append(config)
            return super().create_session(config, ref_image)

    settings = build_video_test_settings()
    app = create_app(
        settings,
        video_pipeline_factory=lambda s: _CapturingVideoPipeline(
            s, chunk_frames=1, simulate_latency=False
        ),
    )
    token = mint_jwt(jwks_signer, modalities=["video"])

    with TestClient(app) as client:
        assert (
            client.post(
                "/session/config",
                headers={"Authorization": f"Bearer {token}"},
                json={"video": {"width": 1280, "height": 720, "output_quality": 85}},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/session/config",
                headers={"Authorization": f"Bearer {token}"},
                json={"video": {"fps": 30}},
            ).status_code
            == 200
        )

        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "auth", "token": token})
            assert ws.receive_json()["type"] == "auth_ok"
            ws.send_json({"type": "start", "video": {"enabled": True}})
            started = ws.receive_json()
            assert started["type"] == "started"
            assert started["video_config"]["width"] == 1280
            assert started["video_config"]["height"] == 720
            assert started["video_config"]["fps"] == 30

    assert len(observed_configs) == 1
    assert observed_configs[0].width == 1280
    assert observed_configs[0].height == 720
    assert observed_configs[0].output_quality == 85
    assert observed_configs[0].fps == 30


def test_oversized_and_conflicting_image_uploads_return_422(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_video_test_settings(max_ref_image_bytes=1024)
    app = create_mock_video_app(settings)
    token = mint_jwt(jwks_signer, modalities=["video"])

    with TestClient(app) as client:
        resp = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {token}"},
            json={"ref_image_base64": base64.b64encode(b"x" * 2048).decode("ascii")},
        )
        assert resp.status_code == 422
        assert "exceeds max allowed size" in resp.json()["detail"]

        conflict = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "ref_image_url": "https://cdn.example.com/a.jpg",
                "ref_image_base64": base64.b64encode(make_jpeg_bytes()).decode("ascii"),
            },
        )
        assert conflict.status_code == 422

        # Whitespace prompt clears previously set prompt preview
        assert (
            client.post(
                "/session/config",
                headers={"Authorization": f"Bearer {token}"},
                json={"prompt": "painted portrait"},
            ).json()["assets"]["has_prompt"]
            is True
        )
        cleared = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {token}"},
            json={"prompt": "   "},
        )
        assert cleared.status_code == 200
        assert cleared.json()["assets"]["has_prompt"] is False


def test_h264_queue_backpressure_preserves_gop_and_flushes_on_idr(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    """Verify full H.264 queue drops incoming P-frames and flushes stale GOP on incoming IDR."""
    in_first_frame = threading.Event()
    gate = threading.Event()

    class _GatedVideoSession(SimulatedVideoSession):
        def push_frame(self, frame: VideoFrameIn):
            if frame.seq == 1:
                in_first_frame.set()
                gate.wait(timeout=3.0)
            return super().push_frame(frame)

    class _GatedVideoPipeline(SimulatedVideoPipeline):
        def create_session(self, config, ref_image=None):
            return _GatedVideoSession(self, config, ref_image)

    settings = build_video_test_settings()
    app = create_app(
        settings,
        video_pipeline_factory=lambda s: _GatedVideoPipeline(
            s, chunk_frames=1, simulate_latency=False
        ),
    )
    token = mint_jwt(jwks_signer, modalities=["video"])

    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "auth_ok"
        ws.send_json({"type": "start", "video": {"enabled": True}})
        assert ws.receive_json()["type"] == "started"

        # Send frame 1 (IDR) and wait until the worker is blocked processing it
        ws.send_bytes(
            pack_frame(
                Track.VIDEO,
                VideoCodec.H264_ANNEXB,
                seq=1,
                pts_us=41_667,
                payload=b"\x00\x00\x00\x01\x65idr1",
                flags=FrameFlags.KEYFRAME,
            )
        )
        assert in_first_frame.wait(timeout=2.0)

        # Fill the 24-slot queue with P-frames 2..25, plus overflow P-frame 26 (dropped)
        for seq in range(2, 27):
            ws.send_bytes(
                pack_frame(
                    Track.VIDEO,
                    VideoCodec.H264_ANNEXB,
                    seq=seq,
                    pts_us=seq * 41_667,
                    payload=b"\x00\x00\x00\x01\x41pframe",
                    flags=FrameFlags.NONE,
                )
            )

        # Sending fresh IDR (seq=27) flushes stale P-frames so seq=27 is processed right after 1
        ws.send_bytes(
            pack_frame(
                Track.VIDEO,
                VideoCodec.H264_ANNEXB,
                seq=27,
                pts_us=27 * 41_667,
                payload=b"\x00\x00\x00\x01\x65idr27",
                flags=FrameFlags.KEYFRAME,
            )
        )
        gate.set()

        frames, _ = _receive_binary_until(ws, count=2, timeout_s=3.0)
        assert [hdr.pts_us for hdr, _ in frames] == [41_667, 27 * 41_667]
        assert [bytes(payload) for _, payload in frames] == [
            b"\x00\x00\x00\x01\x65idr1",
            b"\x00\x00\x00\x01\x65idr27",
        ]
