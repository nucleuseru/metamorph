"""Engine-side dual-track A/V latency alignment and pacing for GStreamer WebRTC egress."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from metamorph_engine.session.telemetry import TrackLatencyTracker
    from metamorph_engine.video.base import VideoFrameOut
    from metamorph_engine.voice.base import AudioChunkOut

type VIDEO_PUSH_CB = Callable[[VideoFrameOut, int, int], Awaitable[None]]
type AUDIO_PUSH_CB = Callable[[np.ndarray, int, int, int], Awaitable[None]]

AV_SYNC_SAFETY_MARGIN_MS = 20.0
AV_SYNC_MAX_HOLD_MS = 1_500.0


@dataclass(slots=True)
class _HeldVideo:
    frame: VideoFrameOut
    release_at_s: float
    pts_ns: int
    duration_ns: int


@dataclass(slots=True)
class _HeldAudio:
    samples: np.ndarray
    sample_rate: int
    release_at_s: float
    pts_ns: int
    duration_ns: int


class EngineAVSyncAligner:
    """Aligns JoyAI video latency and Seed-VC audio latency before GStreamer `appsrc`.

    When both voice and video are active and unpaused, computes a smoothly slewed shared
    playout target latency `max(video_eff, audio_eff) + safety_margin`, holds the faster
    track to match the slower track, paces multi-frame JoyAI bursts and 320ms Seed-VC
    audio blocks into smooth frame/20ms intervals, and stamps synchronized `pts_ns` on
    both `appsrc` streams so `webrtcbin` RTCP Sender Reports drive native browser lip-sync.
    """

    def __init__(
        self,
        *,
        video_tracker: TrackLatencyTracker,
        audio_tracker: TrackLatencyTracker,
        on_video_ready: VIDEO_PUSH_CB | None = None,
        on_audio_ready: AUDIO_PUSH_CB | None = None,
        video_enabled: bool = False,
        audio_enabled: bool = False,
        video_fps: int = 16,
        video_chunk_frames: int = 8,
        audio_slice_ms: int = 10,
        enabled: bool = True,
        safety_margin_ms: float = AV_SYNC_SAFETY_MARGIN_MS,
        max_hold_ms: float = AV_SYNC_MAX_HOLD_MS,
        jitter_multiplier: float = 2.0,
        slew_up_ms_per_s: float = 300.0,
        slew_down_ms_per_s: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._video_tracker = video_tracker
        self._audio_tracker = audio_tracker
        self._on_video_ready = on_video_ready
        self._on_audio_ready = on_audio_ready
        self._video_enabled = video_enabled
        self._audio_enabled = audio_enabled
        self._video_paused = False
        self._audio_paused = False
        self._video_fps = max(1, video_fps)
        self._video_chunk_frames = max(1, video_chunk_frames)
        self._audio_slice_ms = max(5, min(60, int(audio_slice_ms)))
        self._enabled = enabled
        self._safety_margin_ms = max(0.0, safety_margin_ms)
        self._max_hold_ms = max(0.0, max_hold_ms)
        self._jitter_mult = max(0.0, jitter_multiplier)
        self._slew_up_ms_per_s = slew_up_ms_per_s
        self._slew_down_ms_per_s = slew_down_ms_per_s
        self._clock = clock or time.monotonic

        self._target_delay_ms = 0.0
        self._last_slew_s: float | None = None
        self._clock_origin_s: float | None = None
        self._last_video_pts_ns = -1
        self._last_audio_pts_ns = -1
        self._last_video_release_s = 0.0
        self._last_audio_release_s = 0.0

        self._video_hold_ms = 0.0
        self._audio_hold_ms = 0.0

        self._video_q: deque[_HeldVideo] = deque(maxlen=64)
        self._audio_q: deque[_HeldAudio] = deque(maxlen=300)
        self._wake_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._closed = False
            self._task = asyncio.create_task(self._drain_loop(), name="av-sync-aligner")

    async def stop(self) -> None:
        self._closed = True
        self._wake_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._task = None
        self._video_q.clear()
        self._audio_q.clear()

    def set_track_paused(
        self, *, video_paused: bool | None = None, audio_paused: bool | None = None
    ) -> None:
        if video_paused is not None:
            self._video_paused = video_paused
        if audio_paused is not None:
            self._audio_paused = audio_paused
        self._wake_event.set()

    def set_video_fps(self, fps: int) -> None:
        self._video_fps = max(1, fps)

    @property
    def is_dual_sync(self) -> bool:
        return (
            self._enabled
            and self._video_enabled
            and self._audio_enabled
            and not self._video_paused
            and not self._audio_paused
            and self._video_tracker.has_sample
            and self._audio_tracker.has_sample
        )

    @property
    def target_delay_ms(self) -> float:
        return self._target_delay_ms

    def hold_ms(self) -> tuple[float, float]:
        """Return current smoothed `(av_hold_video_ms, av_hold_audio_ms)`."""
        return round(self._video_hold_ms, 2), round(self._audio_hold_ms, 2)

    def _update_target_delay(self, now_s: float) -> float:
        if not self.is_dual_sync:
            raw_target = 0.0
        else:
            v_eff = (
                self._video_tracker.latency_ms + self._jitter_mult * self._video_tracker.jitter_ms
            )
            a_eff = (
                self._audio_tracker.latency_ms + self._jitter_mult * self._audio_tracker.jitter_ms
            )
            raw_target = min(self._max_hold_ms, max(v_eff, a_eff) + self._safety_margin_ms)

        if self._last_slew_s is None:
            self._target_delay_ms = raw_target
            self._last_slew_s = now_s
            return self._target_delay_ms

        dt_s = max(0.0, min(0.5, now_s - self._last_slew_s))
        self._last_slew_s = now_s
        if raw_target > self._target_delay_ms:
            self._target_delay_ms = min(
                raw_target, self._target_delay_ms + self._slew_up_ms_per_s * dt_s
            )
        elif raw_target < self._target_delay_ms:
            down_rate = self._slew_down_ms_per_s if self.is_dual_sync else 1_000.0
            self._target_delay_ms = max(raw_target, self._target_delay_ms - down_rate * dt_s)
        return self._target_delay_ms

    def _ensure_origin(
        self,
        pts_us: int,
        now_s: float,
        tracker: TrackLatencyTracker,
    ) -> float:
        # Prefer the ingress-anchored clock offset from TrackLatencyTracker so intra-chunk
        # burst completions (frames 1..7 of an 8-frame chunk) cannot slew the origin backward.
        tracker_origin = tracker.clock_offset_s
        est_origin = (
            tracker_origin
            if tracker_origin is not None
            else (now_s - (tracker.latency_ms / 1000.0) - (pts_us / 1_000_000.0))
        )
        if self._clock_origin_s is None:
            self._clock_origin_s = est_origin
        else:
            delta = est_origin - self._clock_origin_s
            if abs(delta) > 2.0:
                self._clock_origin_s = est_origin
            elif delta < 0.0:
                self._clock_origin_s += 0.5 * delta
            else:
                self._clock_origin_s += 0.1 * delta
        return self._clock_origin_s

    def submit_video(self, frame: VideoFrameOut, *, now_s: float | None = None) -> None:
        """Schedule a processed video frame for synchronized egress."""
        if self._closed or self._on_video_ready is None:
            return
        now = self._clock() if now_s is None else now_s
        target_ms = self._update_target_delay(now)
        origin_s = self._ensure_origin(frame.pts_us, now, self._video_tracker)

        frame_dur_s = 1.0 / float(self._video_fps)
        duration_ns = round(frame_dur_s * 1_000_000_000)

        if self.is_dual_sync:
            desired_release_s = origin_s + (frame.pts_us / 1_000_000.0) + (target_ms / 1000.0)
            desired_release_s = min(desired_release_s, now + self._max_hold_ms / 1000.0)
            release_at_s = max(now, desired_release_s)
            self._video_hold_ms = max(0.0, (release_at_s - now) * 1000.0)
        else:
            # Smooth full multi-frame JoyAI bursts (typically 8 frames) evenly across frame
            # intervals so tail frames never clump and inflate the browser video jitter buffer.
            max_video_lead_s = max(
                frame_dur_s * 3.0,
                (self._video_chunk_frames - 1) * frame_dur_s * 0.95,
            )
            min_spaced = self._last_video_release_s + frame_dur_s * 0.95
            release_at_s = min(max(now, min_spaced), now + max_video_lead_s)
            self._video_hold_ms = 0.0

        self._last_video_release_s = release_at_s

        raw_pts_ns = int(frame.pts_us * 1000 + round(target_ms * 1_000_000))
        pts_ns = max(self._last_video_pts_ns + 1, max(0, raw_pts_ns))
        self._last_video_pts_ns = pts_ns

        self._video_q.append(
            _HeldVideo(
                frame=frame,
                release_at_s=release_at_s,
                pts_ns=pts_ns,
                duration_ns=duration_ns,
            )
        )
        self._wake_event.set()

    def submit_audio(self, chunk: AudioChunkOut, *, now_s: float | None = None) -> None:
        """Slice a processed audio block into Opus-aligned frames and schedule egress."""
        if self._closed or self._on_audio_ready is None:
            return
        samples = np.asarray(chunk.samples, dtype=np.float32).reshape(-1)
        if samples.size == 0 or chunk.sample_rate <= 0:
            return

        now = self._clock() if now_s is None else now_s
        target_ms = self._update_target_delay(now)
        origin_s = self._ensure_origin(chunk.pts_us, now, self._audio_tracker)

        sr = chunk.sample_rate
        slice_len = max(1, round(sr * self._audio_slice_ms / 1000.0))
        total = samples.shape[0]
        block_dur_s = total / float(sr)
        max_pace_lead_s = max(0.25, block_dur_s * 1.05)
        offset = 0

        first_hold_recorded = False
        while offset < total:
            piece = samples[offset : offset + slice_len]
            piece_dur_s = piece.shape[0] / float(sr)
            piece_dur_ns = round(piece_dur_s * 1_000_000_000)
            piece_pts_us = chunk.pts_us + round(offset * 1_000_000 / float(sr))

            if self.is_dual_sync:
                desired_release_s = origin_s + (piece_pts_us / 1_000_000.0) + (target_ms / 1000.0)
                desired_release_s = min(desired_release_s, now + self._max_hold_ms / 1000.0)
                release_at_s = max(now, desired_release_s)
                if not first_hold_recorded:
                    self._audio_hold_ms = max(0.0, (release_at_s - now) * 1000.0)
                    first_hold_recorded = True
            else:
                # Pace Seed-VC blocks smoothly at 0.95x frame cadence without double-spacing
                # or bursting the tail into the browser NetEQ jitter buffer.
                base_start = max(now, self._last_audio_release_s)
                release_at_s = min(base_start, now + max_pace_lead_s)
                if not first_hold_recorded:
                    self._audio_hold_ms = 0.0
                    first_hold_recorded = True

            self._last_audio_release_s = release_at_s + piece_dur_s * 0.95

            raw_pts_ns = int(piece_pts_us * 1000 + round(target_ms * 1_000_000))
            pts_ns = max(self._last_audio_pts_ns + 1, max(0, raw_pts_ns))
            self._last_audio_pts_ns = pts_ns

            self._audio_q.append(
                _HeldAudio(
                    samples=piece,
                    sample_rate=sr,
                    release_at_s=release_at_s,
                    pts_ns=pts_ns,
                    duration_ns=piece_dur_ns,
                )
            )
            offset += slice_len

        self._wake_event.set()

    async def flush_due(self, *, now_s: float | None = None) -> float | None:
        """Emit all due video/audio items and return seconds until next due item (or None)."""
        now = self._clock() if now_s is None else now_s

        while self._video_q and self._video_q[0].release_at_s <= now + 0.001:
            item = self._video_q.popleft()
            if self._on_video_ready is not None and not self._closed:
                await self._on_video_ready(item.frame, item.pts_ns, item.duration_ns)

        while self._audio_q and self._audio_q[0].release_at_s <= now + 0.001:
            aitem = self._audio_q.popleft()
            if self._on_audio_ready is not None and not self._closed:
                await self._on_audio_ready(
                    aitem.samples, aitem.sample_rate, aitem.pts_ns, aitem.duration_ns
                )

        next_s: float | None = None
        if self._video_q:
            next_s = self._video_q[0].release_at_s - now
        if self._audio_q:
            a_wait = self._audio_q[0].release_at_s - now
            next_s = a_wait if next_s is None else min(next_s, a_wait)
        return max(0.0, next_s) if next_s is not None else None

    async def _drain_loop(self) -> None:
        try:
            while not self._closed:
                self._wake_event.clear()
                wait_s = await self.flush_due()
                if self._closed:
                    break
                if wait_s is None:
                    await self._wake_event.wait()
                elif wait_s > 0.0:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._wake_event.wait(), timeout=wait_s)
        except asyncio.CancelledError:
            return
