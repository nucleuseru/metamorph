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

    # Audio arrives at 11.60s for same capture timestamp pts_us=1_000_000
    clock.now_s = 11.60
    aligner.submit_audio(
        AudioChunkOut(
            samples=np.zeros(441 * 2, dtype=np.float32),  # 40ms @ 22050Hz -> 2 x 20ms slices
            sample_rate=22050,
            seq=2,
            pts_us=1_000_000,
        ),
        now_s=11.60,
    )

    # At 11.70s (>= 11.64s target), both video and first audio slice emit with aligned pts_ns
    await aligner.flush_due(now_s=11.70)
    assert len(emitted_v) == 1
    assert len(emitted_a) == 2
    assert emitted_a[0][0].shape[0] == 441  # 20ms slice
    # Both tracks share identical base target PTS offset for pts_us=1_000_000
    assert abs(emitted_v[0][1] - emitted_a[0][2]) < 5_000_000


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
