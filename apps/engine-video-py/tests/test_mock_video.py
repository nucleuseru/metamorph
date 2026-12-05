"""Unit and integration tests for `SimulatedVideoPipeline` (`ENGINE_BACKEND=mock`)."""

from __future__ import annotations

import io
import time

from _video_helpers import build_video_test_settings, make_jpeg_bytes
from fastapi.testclient import TestClient
from metamorph_engine_video.config import VideoEngineSettings
from metamorph_engine_video.main import create_app
from metamorph_engine_video.pipelines.base import (
    VideoFrameIn,
    VideoFrameOut,
    VideoSessionConfig,
)
from metamorph_engine_video.pipelines.mock_video import (
    SimulatedVideoPipeline,
    SimulatedVideoSession,
    snap_to_align,
)
from metamorph_shared.protocol import FrameFlags, VideoCodec
from PIL import Image


def _collect_frames(
    session: SimulatedVideoSession,
    count: int,
    timeout_s: float = 2.0,
) -> list[VideoFrameOut]:
    frames: list[VideoFrameOut] = []
    deadline = time.monotonic() + timeout_s
    while len(frames) < count and time.monotonic() < deadline:
        batch = session.poll_outputs(timeout=0.05)
        frames.extend(batch)
    return frames


def test_simulated_video_backend_auto_wires_and_reports_mock_health() -> None:
    settings = build_video_test_settings(backend="mock", warmup_on_startup=False)
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend"] == "mock"
        assert body["modality"] == "video"
        assert isinstance(app.state.session_manager.video_pipeline, SimulatedVideoPipeline)


def test_simulated_video_chunking_alignment_and_static_kv_freeze() -> None:
    settings = VideoEngineSettings(
        backend="mock",
        video_width=854,  # Snaps to 864 (nearest multiple of 24)
        video_height=480,
        video_max_inflight_chunks=4,
        warmup_on_startup=False,
    )
    assert snap_to_align(854) == 864
    assert snap_to_align(850) == 840
    assert snap_to_align(480) == 480

    pipe = SimulatedVideoPipeline(settings, chunk_frames=4, simulate_latency=False)
    pipe.warmup(initial_prompt="cyberpunk neon", initial_ref_image=None)

    cfg = VideoSessionConfig(
        prompt="cyberpunk neon",
        width=854,
        height=480,
        num_inference_steps=2,
        freeze_kv_on_static=True,
        static_diff_thresh=1.0,
        max_temporal_ids=4,
        output_quality=70,
    )
    ref_img = Image.new("RGB", (128, 128), color=(220, 80, 40))
    sess = pipe.create_session(cfg, ref_img)
    assert isinstance(sess, SimulatedVideoSession)

    # Corrupt frame returns dropped/invalid_frame gate event
    bad_evt = sess.push_frame(
        VideoFrameIn(payload=b"not-a-jpeg", codec=VideoCodec.MJPEG, seq=0, pts_us=0)
    )
    assert bad_evt is not None
    assert bad_evt.reason == "invalid_frame"

    # Push 1 (chunk 0) + 4 (chunk 1) identical frames -> static KV freeze should trigger on chunk 1
    same_jpeg = make_jpeg_bytes(width=160, height=120, color=(90, 120, 150))
    for i in range(5):
        evt = sess.push_frame(
            VideoFrameIn(
                payload=same_jpeg,
                codec=VideoCodec.MJPEG,
                seq=i + 1,
                pts_us=(i + 1) * 41_667,
            )
        )
        assert evt is None

    out = _collect_frames(sess, 5)
    assert len(out) == 5
    # Chunk 0 (1 frame) ends with END_OF_CHUNK; chunk 1 (4 frames) ends at index 4
    assert out[0].flags & FrameFlags.END_OF_CHUNK
    assert not (out[1].flags & FrameFlags.END_OF_CHUNK)
    assert out[4].flags & FrameFlags.END_OF_CHUNK
    assert [f.pts_us for f in out] == [(i + 1) * 41_667 for i in range(5)]

    # Verify decoded output dimensions snapped to 864x480
    with Image.open(io.BytesIO(out[0].payload)) as im:
        assert im.size == (864, 480)

    # Verify static freeze was detected on chunk 1
    assert sess._frozen_chunks >= 1

    # Non-structural update preserves KV state; structural update resets chunk_idx & KV
    sess.update_config(
        VideoSessionConfig(
            prompt="cyberpunk neon",
            width=854,
            height=480,
            num_inference_steps=2,
            freeze_kv_on_static=True,
            static_diff_thresh=1.0,
            max_temporal_ids=4,
            output_quality=50,
        ),
        ref_img,
    )
    assert sess._chunk_idx == 2

    sess.update_config(
        VideoSessionConfig(
            prompt="watercolor painting",
            width=640,
            height=360,
            num_inference_steps=4,
        ),
        None,
    )
    assert sess._chunk_idx == 0
    assert sess._kv_len == 0

    sess.close()
    pipe.close()


def test_simulated_video_latency_scales_with_settings() -> None:
    compiled = SimulatedVideoPipeline(
        VideoEngineSettings(backend="mock", video_compile_mode="max-autotune-no-cudagraphs"),
        simulate_latency=False,
    )
    eager = SimulatedVideoPipeline(
        VideoEngineSettings(backend="mock", video_compile_mode="none"),
        simulate_latency=False,
    )

    lat_480_2st = compiled.estimate_chunk_latency_ms(
        width=840, height=480, num_inference_steps=2, chunk_idx=1, static_frozen=False
    )
    lat_480_4st = compiled.estimate_chunk_latency_ms(
        width=840, height=480, num_inference_steps=4, chunk_idx=1, static_frozen=False
    )
    lat_720_2st = compiled.estimate_chunk_latency_ms(
        width=1248, height=720, num_inference_steps=2, chunk_idx=1, static_frozen=False
    )
    lat_frozen = compiled.estimate_chunk_latency_ms(
        width=840, height=480, num_inference_steps=2, chunk_idx=1, static_frozen=True
    )
    lat_eager = eager.estimate_chunk_latency_ms(
        width=840, height=480, num_inference_steps=2, chunk_idx=1, static_frozen=False
    )

    assert lat_480_4st > lat_480_2st
    assert lat_720_2st > lat_480_2st
    assert lat_frozen < lat_480_2st
    assert lat_eager > lat_480_2st
