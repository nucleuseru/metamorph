"""End-to-end WebSocket & HTTP asset tests for metamorph-engine-video."""

from __future__ import annotations

import asyncio
import base64
import json
import time

import pytest
from _video_helpers import build_video_test_settings, create_mock_video_app, make_jpeg_bytes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from metamorph_engine_video.assets import VideoAssetLoader
from metamorph_engine_video.pipelines.base import VideoFrameIn, VideoSessionConfig
from metamorph_engine_video.session import VideoStreamSession
from metamorph_shared.assets import AssetError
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
async def test_video_asset_loader_decodes_url_and_base64() -> None:
    jpeg = make_jpeg_bytes(width=80, height=60, color=(200, 100, 50))
    transport = StaticAssetTransport({"https://assets.example.com/ref.jpg": jpeg})
    settings = build_video_test_settings(allowed_asset_hosts="assets.example.com")
    loader = VideoAssetLoader(settings, http_transport=transport)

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
                        "input_codec": "mjpeg",
                        "output_codec": "mjpeg",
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

            # Send 3 frames -> chunk 0 (1 frame) + chunk 1 (2 frames)
            cam_frame = make_jpeg_bytes(width=64, height=48, color=(50, 90, 150))
            for i in range(3):
                ws.send_bytes(
                    pack_frame(
                        Track.VIDEO,
                        VideoCodec.MJPEG,
                        seq=i + 1,
                        pts_us=100_000 + i * 41_667,
                        payload=cam_frame,
                    )
                )

            frames, _ = _receive_binary_until(ws, count=3)
            assert len(frames) == 3
            assert frames[0][0].flags & FrameFlags.KEYFRAME
            assert frames[0][0].flags & FrameFlags.END_OF_CHUNK
            assert frames[2][0].flags & FrameFlags.END_OF_CHUNK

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
    settings = build_video_test_settings()
    app = create_mock_video_app(settings)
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
            assert ws.receive_json()["type"] == "started"

            stream = app.state.session_manager.active_stream
            assert stream is not None
            assert stream.video_config.width == 1280
            assert stream.video_config.height == 720
            assert stream.video_config.output_quality == 85
            assert stream.video_config.fps == 30


def test_oversized_multipart_image_upload_returns_422(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_video_test_settings(max_ref_image_bytes=1024)
    app = create_mock_video_app(settings)
    token = mint_jwt(jwks_signer, modalities=["video"])

    with TestClient(app) as client:
        resp = client.post(
            "/session/assets",
            headers={"Authorization": f"Bearer {token}"},
            files={"ref_image": ("big.jpg", b"x" * 2048, "image/jpeg")},
        )
        assert resp.status_code == 422
        assert "max allowed size" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_h264_queue_backpressure_preserves_gop_and_flushes_on_idr() -> None:
    """Verify full H.264 queue drops incoming P-frames and flushes stale GOP on incoming IDR."""
    pushed: list[VideoFrameIn] = []

    class _DummySess:
        def push_frame(self, frame: VideoFrameIn) -> None:
            pushed.append(frame)

        def poll_outputs(self, timeout: float = 0.05) -> list[Any]:
            del timeout
            return []

        def update_config(self, config: Any, ref_image: Any) -> None:
            del config, ref_image

        def close(self) -> None:
            pass

    from typing import Any, cast

    settings = build_video_test_settings()
    stream = VideoStreamSession(
        session_id="s-h264",
        settings=settings,
        video_pipeline=cast(Any, object()),
        video_config=VideoSessionConfig(input_codec="h264", output_codec="h264"),
        ref_image=None,
        send_bytes_cb=lambda _b: asyncio.sleep(0),
        send_json_cb=lambda _j: asyncio.sleep(0),
    )
    stream._video_session = cast(Any, _DummySess())

    for seq in range(1, 25):
        await stream.submit_binary_frame(
            track=Track.VIDEO,
            codec=int(VideoCodec.H264_ANNEXB),
            flags=FrameFlags.NONE,
            seq=seq,
            pts_us=seq * 1000,
            payload=memoryview(b"pframe"),
        )
    assert stream._video_in_q.full()

    # Incoming P-frame 25 is dropped while queued P1..P24 remain intact
    await stream.submit_binary_frame(
        track=Track.VIDEO,
        codec=int(VideoCodec.H264_ANNEXB),
        flags=FrameFlags.NONE,
        seq=25,
        pts_us=25000,
        payload=memoryview(b"p25"),
    )
    raw_q = cast(Any, stream._video_in_q)._queue
    assert len(raw_q) == 24
    assert raw_q[0][0].seq == 1

    # Incoming IDR flushes stale P-frames and queues only the fresh IDR
    await stream.submit_binary_frame(
        track=Track.VIDEO,
        codec=int(VideoCodec.H264_ANNEXB),
        flags=FrameFlags.KEYFRAME,
        seq=26,
        pts_us=26000,
        payload=memoryview(b"idr26"),
    )
    assert len(raw_q) == 1
    assert raw_q[0][0].seq == 26

    await stream.flush_and_close()
