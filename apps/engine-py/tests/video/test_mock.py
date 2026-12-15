"""Unit and integration tests for lightweight `SimulatedVideoPipeline` (`ENGINE_BACKEND=mock`)."""

from __future__ import annotations

import time

from _testing import make_i420_frame
from _video_helpers import build_video_test_settings
from fastapi.testclient import TestClient
from metamorph_engine.config import EngineSettings
from metamorph_engine.main import create_app
from metamorph_engine.server.protocol import FrameFlags
from metamorph_engine.video.base import VideoFrameIn, VideoFrameOut, VideoSessionConfig
from metamorph_engine.video.mock import SimulatedVideoPipeline, SimulatedVideoSession
from PIL import Image


def _collect_frames(
    session: SimulatedVideoSession,
    count: int,
    timeout_s: float = 2.0,
) -> list[VideoFrameOut]:
    frames: list[VideoFrameOut] = []
    deadline = time.monotonic() + timeout_s
    while len(frames) < count and time.monotonic() < deadline:
        frames.extend(session.poll_outputs(timeout=0.05))
    return frames


def test_simulated_video_backend_auto_wires_and_reports_mock_health() -> None:
    settings = build_video_test_settings(backend="mock", warmup_on_startup=False)
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend"] == "mock"
        assert body["enabled_modalities"] == ["video"]


def test_simulated_video_chunk_buffering_and_i420_flags() -> None:
    settings = EngineSettings(backend="mock", warmup_on_startup=False)
    pipe = SimulatedVideoPipeline(settings, chunk_frames=3, simulate_latency=False)
    pipe.warmup()

    cfg = VideoSessionConfig(prompt="cyberpunk neon", width=64, height=48, output_quality=70)
    ref_img = Image.new("RGB", (64, 64), color=(220, 80, 40))
    sess = pipe.create_session(cfg, ref_img)
    assert isinstance(sess, SimulatedVideoSession)

    # First 2 frames buffer until chunk_frames=3 is reached
    for i in range(2):
        assert (
            sess.push_frame(
                VideoFrameIn(
                    i420=make_i420_frame(64, 48, fill=100 + i),
                    width=64,
                    height=48,
                    seq=i + 1,
                    pts_us=(i + 1) * 41_667,
                )
            )
            is None
        )
    assert sess.poll_outputs(timeout=0.01) == []

    # 3rd frame flushes the chunk
    assert (
        sess.push_frame(
            VideoFrameIn(
                i420=make_i420_frame(64, 48, fill=102),
                width=64,
                height=48,
                seq=3,
                pts_us=3 * 41_667,
            )
        )
        is None
    )
    out = _collect_frames(sess, 3)
    assert len(out) == 3
    assert all(f.width == 64 and f.height == 48 and f.i420.shape == (72, 64) for f in out)
    assert out[0].flags & FrameFlags.KEYFRAME
    assert not (out[1].flags & FrameFlags.END_OF_CHUNK)
    assert out[2].flags & FrameFlags.END_OF_CHUNK
    assert [f.pts_us for f in out] == [41_667, 83_334, 125_001]

    sess.update_config(VideoSessionConfig(prompt="watercolor", width=64, height=48), None)
    sess.close()
    pipe.close()
