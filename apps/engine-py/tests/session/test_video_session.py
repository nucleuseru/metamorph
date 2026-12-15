"""End-to-end WebRTC & HTTP asset tests for metamorph-engine (video)."""

from __future__ import annotations

import base64
import time

import pytest
from _testing import (
    SAMPLE_OFFER_SDP,
    FakeWebRtcHub,
    StaticAssetTransport,
    make_i420_frame,
    mint_jwt,
)
from _video_helpers import build_video_test_settings, create_mock_video_app, make_jpeg_bytes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from metamorph_engine.main import create_app
from metamorph_engine.server.protocol import FrameFlags
from metamorph_engine.session.assets import AssetError, AssetLoader
from metamorph_engine.video.base import VideoFrameIn, VideoSessionConfig
from metamorph_engine.video.mock import SimulatedVideoPipeline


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
        av_sync_enabled=False,
    )
    app = create_mock_video_app(settings, chunk_frames=2, asset_transport=transport)
    token = mint_jwt(jwks_signer, modalities=["video"])
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        status = client.get("/session/status", headers=headers).json()
        assert status["assets"]["has_prompt"] is True
        assert status["assets"]["has_ref_image"] is True
        assert status["assets"]["video_ready"] is True
        assert status["assets"]["voice_ready"] is False

        # Voice config patch is forbidden on video-only engine
        bad_cfg = client.post(
            "/session/config",
            headers=headers,
            json={"audio": {"passthrough": True}},
        )
        assert bad_cfg.status_code == 403

        offer = client.post(
            "/webrtc/offer",
            headers=headers,
            json={
                "sdp": SAMPLE_OFFER_SDP,
                "config": {"video": {"enabled": True, "width": 64, "height": 48, "fps": 24}},
            },
        )
        assert offer.status_code == 201
        ans = offer.json()
        assert ans["video_active"] is True
        assert ans["voice_active"] is False

        peer = app.state.test_webrtc_hub.latest
        for i in range(4):
            peer.inject_video(
                VideoFrameIn(
                    i420=make_i420_frame(64, 48, fill=50 + i),
                    width=64,
                    height=48,
                    seq=i + 1,
                    pts_us=100_000 + i * 41_667,
                )
            )

        deadline = time.monotonic() + 2.0
        while len(peer.video_out) < 4 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(peer.video_out) == 4
        assert peer.video_out[0][0].flags & FrameFlags.KEYFRAME
        assert peer.video_out[1][0].flags & FrameFlags.END_OF_CHUNK
        assert peer.video_out[3][0].flags & FrameFlags.END_OF_CHUNK

        # Hot-swap to V2V by clearing ref_image and updating prompt over DataChannel
        peer.inject_control(
            {
                "type": "update_config",
                "prompt": "oil painting style",
                "clear_ref_image": True,
                "video": {"output_quality": 90},
            }
        )
        upd = next((m for m in peer.control_out if m.get("type") == "config_updated"), None)
        assert upd is not None
        assert upd["hot_swapped"] is True
        assert upd["assets"]["has_ref_image"] is False
        assert upd["assets"]["prompt_preview"] == "oil painting style"
        assert len(peer.bitrates) >= 2

        status_resp = client.get("/session/status", headers=headers)
        assert status_resp.status_code == 200
        sync_data = status_resp.json()["sync"]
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
    hub = FakeWebRtcHub()
    app = create_app(
        settings,
        video_pipeline_factory=lambda s: _CapturingVideoPipeline(
            s, chunk_frames=1, simulate_latency=False
        ),
        webrtc_transport_factory=hub,
    )
    token = mint_jwt(jwks_signer, modalities=["video"])
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        assert (
            client.post(
                "/session/config",
                headers=headers,
                json={"video": {"width": 1280, "height": 720, "output_quality": 85}},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/session/config",
                headers=headers,
                json={"video": {"fps": 30}},
            ).status_code
            == 200
        )

        ans = client.post(
            "/webrtc/offer",
            headers=headers,
            json={"sdp": SAMPLE_OFFER_SDP, "config": {"video": {"enabled": True}}},
        )
        assert ans.status_code == 201
        body = ans.json()
        assert body["video_config"]["width"] == 1280
        assert body["video_config"]["height"] == 720
        assert body["video_config"]["fps"] == 30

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
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        resp = client.post(
            "/session/config",
            headers=headers,
            json={"ref_image_base64": base64.b64encode(b"x" * 2048).decode("ascii")},
        )
        assert resp.status_code == 422
        assert "exceeds max allowed size" in resp.json()["detail"]

        conflict = client.post(
            "/session/config",
            headers=headers,
            json={
                "ref_image_url": "https://cdn.example.com/a.jpg",
                "ref_image_base64": base64.b64encode(make_jpeg_bytes()).decode("ascii"),
            },
        )
        assert conflict.status_code == 422

        assert (
            client.post(
                "/session/config",
                headers=headers,
                json={"prompt": "painted portrait"},
            ).json()["assets"]["has_prompt"]
            is True
        )
        cleared = client.post("/session/config", headers=headers, json={"prompt": "   "})
        assert cleared.status_code == 200
        assert cleared.json()["assets"]["has_prompt"] is False
