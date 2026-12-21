"""Unit tests for engine-side dual-track A/V latency alignment (`EngineAVSyncAligner`)."""

from __future__ import annotations

import numpy as np
import pytest
from _testing import make_i420_frame
from metamorph_engine.server.protocol import Track
from metamorph_engine.session.telemetry import TrackLatencyTracker
from metamorph_engine.video.base import VideoFrameOut
from metamorph_engine.voice.base import AudioChunkOut
from metamorph_engine.webrtc.av_sync import EngineAVSyncAligner


class _FakeClock:
    def __init__(self, now_s: float = 100.0) -> None:
        self.now_s = now_s

    def __call__(self) -> float:
        return self.now_s


@pytest.mark.asyncio
async def test_single_track_video_has_zero_cross_track_hold() -> None:
    clock = _FakeClock(10.0)
    v_tracker = TrackLatencyTracker(Track.VIDEO, clock=clock)
    a_tracker = TrackLatencyTracker(Track.AUDIO, clock=clock)
    emitted_v: list[tuple[VideoFrameOut, int, int]] = []

    async def _on_v(frame: VideoFrameOut, pts_ns: int, dur_ns: int) -> None:
        emitted_v.append((frame, pts_ns, dur_ns))

    aligner = EngineAVSyncAligner(
        video_tracker=v_tracker,
        audio_tracker=a_tracker,
        on_video_ready=_on_v,
        video_enabled=True,
        audio_enabled=False,
        video_fps=24,
        clock=clock,
    )

    v_tracker.note_ingress(0, now_s=10.0)
    v_tracker.note_egress(0, completed_at_s=10.4)
    clock.now_s = 10.4

    aligner.submit_video(
        VideoFrameOut(i420=make_i420_frame(64, 48), width=64, height=48, seq=1, pts_us=0),
        now_s=10.4,
    )
    assert aligner.hold_ms() == (0.0, 0.0)
    await aligner.flush_due(now_s=10.4)
    assert len(emitted_v) == 1
    assert emitted_v[0][1] == 0


@pytest.mark.asyncio
async def test_dual_track_holds_faster_video_to_match_slower_audio() -> None:
    clock = _FakeClock(10.0)
    v_tracker = TrackLatencyTracker(Track.VIDEO, clock=clock)
    a_tracker = TrackLatencyTracker(Track.AUDIO, clock=clock)
    emitted_v: list[tuple[VideoFrameOut, int, int]] = []
    emitted_a: list[tuple[np.ndarray, int, int, int]] = []

    async def _on_v(frame: VideoFrameOut, pts_ns: int, dur_ns: int) -> None:
        emitted_v.append((frame, pts_ns, dur_ns))

    async def _on_a(samples: np.ndarray, sr: int, pts_ns: int, dur_ns: int) -> None:
        emitted_a.append((samples, sr, pts_ns, dur_ns))

    aligner = EngineAVSyncAligner(
        video_tracker=v_tracker,
        audio_tracker=a_tracker,
        on_video_ready=_on_v,
        on_audio_ready=_on_a,
        video_enabled=True,
        audio_enabled=True,
        video_fps=24,
        safety_margin_ms=40.0,
        clock=clock,
    )

    # Both capture at pts_us=0 (t=10.0s); video finishes in 300ms, audio finishes in 600ms
    v_tracker.note_ingress(0, now_s=10.0)
    a_tracker.note_ingress(0, now_s=10.0)
    v_tracker.note_egress(0, completed_at_s=10.30)
    a_tracker.note_egress(0, completed_at_s=10.60)

    # Submit frame captured at pts_us=1_000_000 (t=11.0s), processed by video at t=11.30s
    clock.now_s = 11.30
    aligner.submit_video(
        VideoFrameOut(i420=make_i420_frame(64, 48), width=64, height=48, seq=2, pts_us=1_000_000),
        now_s=11.30,
    )
    hold_v, _ = aligner.hold_ms()
    # Target delay ~640ms -> video arrived at +300ms so should hold ~340ms
    assert hold_v >= 250.0

    # Not yet due at 11.40s
    await aligner.flush_due(now_s=11.40)
    assert len(emitted_v) == 0

    # Audio arrives at 11.60s for same capture timestamp pts_us=1_000_000 (40ms @ 48kHz -> 4 x 10ms)
    clock.now_s = 11.60
    aligner.submit_audio(
        AudioChunkOut(
            samples=np.zeros(480 * 4, dtype=np.float32),
            sample_rate=48000,
            seq=2,
            pts_us=1_000_000,
        ),
        now_s=11.60,
    )

    # At 11.70s (>= 11.64s target), both video and audio slices emit with aligned pts_ns
    await aligner.flush_due(now_s=11.70)
    assert len(emitted_v) == 1
    assert len(emitted_a) == 4
    assert emitted_a[0][0].shape[0] == 480  # 10ms slice @ 48kHz
    # Both tracks share identical base target PTS offset for pts_us=1_000_000
    assert abs(emitted_v[0][1] - emitted_a[0][2]) < 5_000_000


@pytest.mark.asyncio
async def test_audio_slice_ms_20_override_preserves_20ms_slices() -> None:
    clock = _FakeClock(10.0)
    v_tracker = TrackLatencyTracker(Track.VIDEO, clock=clock)
    a_tracker = TrackLatencyTracker(Track.AUDIO, clock=clock)
    emitted_a: list[tuple[np.ndarray, int, int, int]] = []

    async def _on_a(samples: np.ndarray, sr: int, pts_ns: int, dur_ns: int) -> None:
        emitted_a.append((samples, sr, pts_ns, dur_ns))

    aligner = EngineAVSyncAligner(
        video_tracker=v_tracker,
        audio_tracker=a_tracker,
        on_audio_ready=_on_a,
        video_enabled=False,
        audio_enabled=True,
        audio_slice_ms=20,
        clock=clock,
    )
    aligner.submit_audio(
        AudioChunkOut(
            samples=np.zeros(441 * 2, dtype=np.float32),
            sample_rate=22050,
            seq=1,
            pts_us=0,
        ),
        now_s=10.0,
    )
    await aligner.flush_due(now_s=10.1)
    assert len(emitted_a) == 2
    assert emitted_a[0][0].shape[0] == 441
    assert emitted_a[1][0].shape[0] == 441


@pytest.mark.asyncio
async def test_chunk_start_video_egress_eliminates_phantom_jitter_and_origin_drift() -> None:
    """Sampling note_egress on chunk start only prevents 8-frame bursts from inflating jitter."""
    clock = _FakeClock(100.0)
    v_tracker = TrackLatencyTracker(Track.VIDEO, clock=clock)
    a_tracker = TrackLatencyTracker(Track.AUDIO, clock=clock)

    fps = 30
    frame_s = 1.0 / fps
    chunk_frames = 8
    true_chunk_lat_s = 0.350  # Constant 350ms latency from frame 0 ingress to chunk egress

    # Simulate 10 chunks of 8 frames arriving continuously; each chunk bursts out within 7ms.
    for chunk_idx in range(10):
        base_frame = chunk_idx * chunk_frames
        chunk_start_ingress_s = 100.0 + base_frame * frame_s
        for f_off in range(chunk_frames):
            f_idx = base_frame + f_off
            pts_us = round(f_idx * frame_s * 1_000_000)
            v_tracker.note_ingress(pts_us, now_s=100.0 + f_idx * frame_s)

        # Only frame 0 of each chunk calls note_egress (matching START_OF_CHUNK behavior)
        first_pts_us = round(base_frame * frame_s * 1_000_000)
        v_tracker.note_egress(first_pts_us, completed_at_s=chunk_start_ingress_s + true_chunk_lat_s)

    assert v_tracker.latency_ms == pytest.approx(350.0, abs=1.0)
    assert v_tracker.jitter_ms < 2.0
    # Ingress-anchored clock_offset_s matches 100.0s (pts_us=0 arrived at t=100.0s)
    assert v_tracker.clock_offset_s == pytest.approx(100.0, abs=0.002)

    # Even if aligner's origin is initialized from frame 7 (233ms after frame 0), it uses
    # the ingress-anchored clock_offset_s instead of drifting by ~233ms.
    a_tracker.note_ingress(0, now_s=100.0)
    a_tracker.note_egress(0, completed_at_s=100.35)
    emitted_v: list[tuple[VideoFrameOut, int, int]] = []

    async def _on_v(frame: VideoFrameOut, pts_ns: int, dur_ns: int) -> None:
        emitted_v.append((frame, pts_ns, dur_ns))

    aligner = EngineAVSyncAligner(
        video_tracker=v_tracker,
        audio_tracker=a_tracker,
        on_video_ready=_on_v,
        video_enabled=True,
        audio_enabled=True,
        video_fps=fps,
        video_chunk_frames=chunk_frames,
        safety_margin_ms=20.0,
        clock=clock,
    )
    frame7_pts_us = round(7 * frame_s * 1_000_000)
    aligner.submit_video(
        VideoFrameOut(
            i420=make_i420_frame(64, 48), width=64, height=48, seq=8, pts_us=frame7_pts_us
        ),
        now_s=100.357,
    )
    assert aligner._clock_origin_s == pytest.approx(100.0, abs=0.005)
    assert aligner.target_delay_ms < 375.0


@pytest.mark.asyncio
async def test_single_track_voice_has_no_double_pacing_or_carryover() -> None:
    """Single-track voice releases slice 0 immediately and carries zero backlog into next block."""
    clock = _FakeClock(50.0)
    v_tracker = TrackLatencyTracker(Track.VIDEO, clock=clock)
    a_tracker = TrackLatencyTracker(Track.AUDIO, clock=clock)
    emitted_times: list[float] = []

    async def _on_a(samples: np.ndarray, sr: int, pts_ns: int, dur_ns: int) -> None:
        del samples, sr, pts_ns, dur_ns
        emitted_times.append(clock.now_s)

    aligner = EngineAVSyncAligner(
        video_tracker=v_tracker,
        audio_tracker=a_tracker,
        on_audio_ready=_on_a,
        video_enabled=False,
        audio_enabled=True,
        audio_slice_ms=10,
        clock=clock,
    )

    # Block 1: 200ms @ 48kHz -> 20 x 10ms slices arrive at t=50.000
    aligner.submit_audio(
        AudioChunkOut(
            samples=np.zeros(9600, dtype=np.float32),
            sample_rate=48000,
            seq=1,
            pts_us=0,
        ),
        now_s=50.0,
    )
    # First slice MUST release immediately at t=50.0 (not delayed by +9ms!)
    await aligner.flush_due(now_s=50.0)
    assert len(emitted_times) == 1

    # All 20 slices finish by 50.0 + 19 * 0.0095 = 50.1805s (before next 200ms block arrives)
    clock.now_s = 50.185
    await aligner.flush_due(now_s=50.185)
    assert len(emitted_times) == 20

    # Block 2 arrives 200ms later at t=50.200: its first slice must ALSO release immediately!
    clock.now_s = 50.200
    aligner.submit_audio(
        AudioChunkOut(
            samples=np.zeros(9600, dtype=np.float32),
            sample_rate=48000,
            seq=2,
            pts_us=200_000,
        ),
        now_s=50.200,
    )
    await aligner.flush_due(now_s=50.200)
    assert len(emitted_times) == 21


@pytest.mark.asyncio
async def test_single_track_video_8_frame_chunk_paces_smoothly_without_tail_burst() -> None:
    """8-frame bursts @ 30fps pace smoothly across ~222ms with no tail bunching."""
    clock = _FakeClock(20.0)
    v_tracker = TrackLatencyTracker(Track.VIDEO, clock=clock)
    a_tracker = TrackLatencyTracker(Track.AUDIO, clock=clock)
    release_times: list[float] = []

    async def _on_v(frame: VideoFrameOut, pts_ns: int, dur_ns: int) -> None:
        del frame, pts_ns, dur_ns
        release_times.append(clock.now_s)

    aligner = EngineAVSyncAligner(
        video_tracker=v_tracker,
        audio_tracker=a_tracker,
        on_video_ready=_on_v,
        video_enabled=True,
        audio_enabled=False,
        video_fps=30,
        video_chunk_frames=8,
        clock=clock,
    )

    frame_s = 1.0 / 30.0
    for i in range(8):
        aligner.submit_video(
            VideoFrameOut(
                i420=make_i420_frame(64, 48),
                width=64,
                height=48,
                seq=i + 1,
                pts_us=round(i * frame_s * 1_000_000),
            ),
            now_s=20.0,
        )

    # Step clock by 1ms over 250ms and record exact release time of each frame
    for step_ms in range(250):
        clock.now_s = 20.0 + step_ms / 1000.0
        await aligner.flush_due(now_s=clock.now_s)

    assert len(release_times) == 8
    assert release_times[0] == pytest.approx(20.0, abs=0.002)
    # Every inter-frame gap must be ~31-32ms (0.95 / 30s), never bunched at 0ms!
    gaps_ms = [(release_times[i] - release_times[i - 1]) * 1000.0 for i in range(1, 8)]
    assert all(25.0 <= gap <= 38.0 for gap in gaps_ms), f"Unexpected frame gaps: {gaps_ms}"
    # Entire 8-frame chunk finishes before the next chunk arrives (+266.7ms)
    assert (release_times[-1] - release_times[0]) < 0.250


@pytest.mark.asyncio
async def test_pausing_audio_drops_aligner_out_of_dual_sync() -> None:
    clock = _FakeClock(10.0)
    v_tracker = TrackLatencyTracker(Track.VIDEO, clock=clock)
    a_tracker = TrackLatencyTracker(Track.AUDIO, clock=clock)
    v_tracker.note_ingress(0, now_s=10.0)
    a_tracker.note_ingress(0, now_s=10.0)
    v_tracker.note_egress(0, completed_at_s=10.2)
    a_tracker.note_egress(0, completed_at_s=10.7)

    aligner = EngineAVSyncAligner(
        video_tracker=v_tracker,
        audio_tracker=a_tracker,
        video_enabled=True,
        audio_enabled=True,
        clock=clock,
    )
    assert aligner.is_dual_sync is True

    aligner.set_track_paused(audio_paused=True)
    assert aligner.is_dual_sync is False

    aligner.set_track_paused(audio_paused=False)
    assert aligner.is_dual_sync is True
